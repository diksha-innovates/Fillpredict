"""
Fillpredict: predicting limit-order fill probability from order-book
microstructure features, using a realistically-structured LOB simulation.

Why this is a real quant-desk problem:
Execution / market-making desks constantly decide where to place resting limit
orders. The probability that a passive order at a given price/queue-position
fills before being canceled (or before the market moves away) drives choices
like "post at best vs one tick behind" and order sizing. This is a core
microstructure ML problem distinct from generic classification because:
  - Features are structurally constrained (distance from mid, queue position,
    relative order size, short-term volatility) and causally linked to a
    latent diffusion/queueing process, not arbitrary tabular columns.
  - Calibration matters more than raw accuracy: a mis-calibrated fill-probability
    model leads to systematically wrong expected-value calculations in an
    execution algo, not just "wrong predictions" in the abstract.

Simulation model:
We simulate a simplified limit order book with price levels around a mid-price
that follows a random walk with stochastic volatility. For each synthetically
placed resting limit order we track:
  - distance_ticks: distance from mid at placement (in ticks)
  - queue_position: proxy for number of shares ahead in the queue at that price
  - rel_size: order size relative to visible depth at that price level
  - recent_vol: realized volatility of mid-price in the preceding window
and the ground-truth LABEL: did the order get filled within its horizon
(before cancellation/expiry), using a stylized fill mechanism where fill
probability is a known (but noisy, hidden-to-the-model) function of these
variables, making the task genuinely learnable but non-trivial.

Train logistic regression + gradient boosting, evaluate with AUC, PR-AUC,
and reliability (calibration) curves.

Run: python fillpredict.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve

np.random.seed(123)

N_ORDERS = 60000


def simulate_mid_price_path(n_steps, dt_vol_half_life=50):
    """Mid price random walk with stochastic (regime-switching) volatility."""
    vol = np.zeros(n_steps)
    vol[0] = 0.02
    for t in range(1, n_steps):
        vol[t] = max(0.005, vol[t - 1] + np.random.normal(0, 0.001))
    rets = np.random.normal(0, vol)
    mid = 100 * np.exp(np.cumsum(rets))
    return mid, vol


def simulate_orders(n_orders=N_ORDERS):
    """
    Simulate resting limit orders with microstructure features and a
    stylized-but-realistic fill mechanism:
      - closer to mid (smaller distance_ticks) => much higher fill prob
      - lower queue_position (fewer shares ahead) => higher fill prob
      - larger rel_size (relative to depth) => lower fill prob (harder to fully fill)
      - higher recent_vol => higher fill prob (more price movement sweeps the level)
    True probability follows a logistic function of these features with
    interaction terms + genuine Bernoulli noise, so no model gets it "perfect".
    """
    n_steps = n_orders // 3 + 100
    mid, vol_path = simulate_mid_price_path(n_steps)

    distance_ticks = np.random.choice([0, 1, 2, 3, 4, 5, 7, 10], size=n_orders,
                                       p=[0.22, 0.20, 0.16, 0.12, 0.10, 0.08, 0.07, 0.05])
    queue_position = np.random.exponential(scale=800, size=n_orders).clip(0, 8000)
    depth_at_level = np.random.exponential(scale=1500, size=n_orders).clip(100, 20000)
    order_size = np.random.exponential(scale=300, size=n_orders).clip(10, 5000)
    rel_size = order_size / depth_at_level

    t_idx = np.random.randint(0, n_steps, size=n_orders)
    recent_vol = vol_path[t_idx]

    # Standardized structural score -> true fill probability via logistic link
    z = (
        1.6
        - 0.55 * distance_ticks
        - 0.00045 * queue_position
        - 1.1 * rel_size
        + 28.0 * recent_vol
        - 0.35 * distance_ticks * rel_size  # interaction: far + large size compounds badly
    )
    true_p = 1 / (1 + np.exp(-z))
    filled = np.random.binomial(1, true_p)

    df = pd.DataFrame({
        "distance_ticks": distance_ticks,
        "queue_position": queue_position,
        "rel_size": rel_size,
        "recent_vol": recent_vol,
        "true_p": true_p,
        "filled": filled,
    })
    return df


def evaluate_model(name, model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    pred = model.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, pred)
    ap = average_precision_score(yte, pred)
    brier = brier_score_loss(yte, pred)
    return model, pred, {"model": name, "AUC": auc, "PR_AUC": ap, "Brier": brier}


def calibration_table(yte, pred, n_bins=10):
    frac_pos, mean_pred = calibration_curve(yte, pred, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({
        "bucket_mean_predicted_p": mean_pred.round(4),
        "bucket_actual_fill_rate": frac_pos.round(4),
        "gap": (mean_pred - frac_pos).round(4),
    })


def main():
    df = simulate_orders()
    print(f"[data] Simulated {len(df)} resting limit orders with LOB microstructure features.")
    print(f"[data] Overall empirical fill rate: {df['filled'].mean():.3f}  (true avg prob: {df['true_p'].mean():.3f})")

    feature_cols = ["distance_ticks", "queue_position", "rel_size", "recent_vol"]
    X = df[feature_cols].values
    y = df["filled"].values

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    print(f"[split] train={len(Xtr)}  test={len(Xte)}")

    logit, pred_logit, res_logit = evaluate_model(
        "LogisticRegression", LogisticRegression(max_iter=1000), Xtr, ytr, Xte, yte)

    gbm, pred_gbm, res_gbm = evaluate_model(
        "GradientBoosting", HistGradientBoostingClassifier(max_depth=4, max_iter=200,
                                                            learning_rate=0.08, random_state=0),
        Xtr, ytr, Xte, yte)

    results = pd.DataFrame([res_logit, res_gbm]).set_index("model")
    print("\n[results] Discrimination + calibration-error metrics on held-out test set:")
    print(results.round(4).to_string())

    print("\n[calibration] Logistic Regression — predicted vs actual fill rate by decile:")
    print(calibration_table(yte, pred_logit).to_string(index=False))

    print("\n[calibration] GradientBoosting — predicted vs actual fill rate by decile:")
    print(calibration_table(yte, pred_gbm).to_string(index=False))

    # Feature importance for logistic (coefficients) for interpretability
    print("\n[interpretability] Logistic regression standardized-ish coefficients:")
    for f, c in zip(feature_cols, logit.coef_[0]):
        print(f"  {f:16s} coef={c:+.5f}")

    df.to_csv("fillpredict_orders.csv", index=False)
    print("\n[output] Saved simulated order dataset to fillpredict_orders.csv")


if __name__ == "__main__":
    main()
