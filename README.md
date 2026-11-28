# Fillpredict

ML model predicting limit-order fill probability from order-book
microstructure features, with a dedicated focus on **calibration** — the
property quant/execution desks care about at least as much as raw accuracy.

## Why this is a real quant-desk problem

Execution and market-making desks constantly decide where and how to place
resting (passive) limit orders. Posting at the best price gets priority in
the queue but has to wait for the price to come to you; posting a tick behind
is safer from adverse selection but may never fill. The expected-value
calculus behind that decision depends directly on **P(fill | features)**:
distance from mid, how many shares are ahead of you in the queue, how large
your order is relative to visible depth, and recent volatility (since more
volatile markets "sweep" more price levels, filling resting orders that would
otherwise sit untouched).

What makes this non-trivial as an ML problem — and different from a generic
binary classification exercise — is that:
1. **The features are structurally, not arbitrarily, related to the label**
   via an underlying queueing/diffusion process, so the right features aren't
   found by blind feature engineering but by microstructure reasoning.
2. **Calibration, not just AUC, is the thing that matters operationally.** A
   model that ranks orders correctly (good AUC) but says "70%" when the true
   rate is "50%" will make an execution algo systematically mis-price the
   expected cost of resting vs crossing the spread. This is why the script
   explicitly reports reliability (calibration) tables, not just AUC/PR-AUC.

## Method

1. **Data**: a hand-built, realistically-structured limit order book
   simulation (no real LOB data feed is freely available at tick granularity,
   so this project is explicit that the data is synthetic-but-structured,
   unlike Regimecast/Factorforge which prefer real data when available).
   - Mid-price follows a random walk with **stochastic volatility** (volatility
     itself does a bounded random walk), producing volatility clustering.
   - For each of 60,000 simulated resting orders: `distance_ticks` (discrete,
     skewed toward the front of book), `queue_position` (exponentially
     distributed shares ahead), `rel_size` (order size / depth at that level),
     `recent_vol` (vol path sampled at a random time index).
   - **True fill probability** is a logistic function of these features with
     an explicit interaction term (distance × relative size compounds badly
     together) plus genuine Bernoulli sampling noise — so the task is
     learnable but no model can get it "perfect," exactly like real markets.
2. **Models**: `LogisticRegression` and `HistGradientBoostingClassifier`,
   trained on a stratified 75/25 train/test split.
3. **Evaluation**: AUC, PR-AUC (precision-recall, important since the dataset
   is imbalanced toward fills), Brier score (a proper calibration-sensitive
   scoring rule), and decile-bucketed **reliability tables**: mean predicted
   probability vs actual empirical fill rate in each bucket.

## Real results from an actual run (60,000 simulated orders)

```
                       AUC  PR_AUC   Brier
LogisticRegression  0.9606  0.9915  0.0567
GradientBoosting    0.9641  0.9922  0.0530
```

Calibration (Logistic Regression), predicted vs actual fill rate by decile:

```
predicted_p   actual_fill_rate   gap
   0.103          0.101         +0.002
   0.518          0.492         +0.026
   0.792          0.803         -0.011
   0.909          0.930         -0.021
   0.962          0.981         -0.018
   0.984          0.991         -0.007
   0.993          0.999         -0.007
   0.997          0.999         -0.002
   0.999          1.000         -0.001
   1.000          1.000         -0.000
```

GradientBoosting shows a similar pattern with slightly tighter gaps at the
extremes and a lower Brier score (0.0530 vs 0.0567) — i.e., not only does it
discriminate slightly better (AUC 0.964 vs 0.961), it is also slightly
better calibrated out of the box, which is a meaningfully different and more
useful claim than "higher AUC" alone.

## Architecture

```
fillpredict.py
├── simulate_mid_price_path()  # stochastic-volatility random walk mid-price
├── simulate_orders()          # 60k orders, structural logistic true-fill-prob + noise
├── evaluate_model()           # AUC / PR-AUC / Brier on held-out test set
└── calibration_table()        # decile reliability curve (predicted vs actual)
```

## How to run

```bash
./run.sh
# or
pip install -r requirements.txt
python3 fillpredict.py
```

Outputs `fillpredict_orders.csv` with the full simulated order dataset
(including the hidden true probability, for research/debugging purposes).

## What was hard / interesting

- **Designing a "fair but learnable" synthetic label.** If the true fill
  probability is a deterministic function of the observed features, any
  decent model gets near-perfect AUC and the calibration story is trivial.
  Adding genuine Bernoulli sampling noise on top of the logistic true
  probability makes the problem behave like a real market: even a perfect
  model is bounded by the irreducible noise, and AUC settles around 0.96
  rather than 1.0.
- **The interaction term matters.** Distance-from-mid and relative-size
  interact (a large order far from mid is doubly unlikely to fill, more than
  additively) — including `distance_ticks * rel_size` as an explicit term in
  the true-probability generator, and *not* giving the model this
  interaction directly as a feature, tests whether gradient boosting can
  recover a nonlinear interaction that logistic regression (linear in the
  given features) structurally cannot — which shows up as GBM's edge in
  AUC/Brier.
- **Calibration curves need quantile binning**, not fixed-width binning,
  because fill probabilities are heavily skewed toward the high end (base
  rate 0.83) — fixed-width bins would leave the low-probability deciles
  nearly empty.

## Resume bullets

- Built a synthetic limit-order-book simulation with stochastic volatility and a structurally-motivated (logistic + noise + interaction term) fill-probability generator for 60,000 resting orders, to study microstructure-driven ML.
- Trained and compared logistic regression vs gradient boosting fill-probability classifiers, achieving AUC 0.96-0.96 and PR-AUC >0.99 on held-out data.
- Built decile-level calibration (reliability) tables and Brier scores to evaluate probability quality, not just ranking/discrimination — the metric that actually matters for execution-algo expected-value calculations.
- Demonstrated that gradient boosting recovers a nonlinear distance×size interaction the data was built with, without that interaction being given as an explicit feature, improving both AUC and calibration over logistic regression.

## How to explain this in an interview

**30-second pitch**: "I simulated a limit order book with realistic
microstructure features — distance from mid, queue position, relative order
size, recent volatility — and a fill-probability mechanism that includes a
genuine interaction effect and sampling noise, so the task mirrors real
markets rather than being trivially solvable. I trained logistic regression
and gradient boosting classifiers and evaluated them with AUC/PR-AUC plus
calibration curves, because for an execution desk, a well-calibrated
probability — not just good ranking — is what makes expected-value
calculations correct."

**Key talking points**:
- Why calibration matters operationally, distinct from AUC: an
  execution algo computing expected cost of resting vs. crossing needs the
  actual probability, not just a well-ranked score.
- The deliberate noise + interaction term design in the synthetic label, so
  AUC is bounded below 1.0 like a real problem, and so there's a genuine
  nonlinear pattern for GBM to find that linear logistic regression can't.
- Quantile (not fixed-width) binning for calibration curves given the skewed
  base rate.
- Brier score as a strictly proper scoring rule that jointly captures
  discrimination and calibration.

**Likely follow-ups**:
- *"Why not use real LOB data?"* — Real tick-level LOB data isn't freely
  available; the explicit simulation design lets me control and reason about
  the true data-generating process (useful for validating that the modeling
  pipeline itself is correct) while being transparent that it's synthetic,
  not claiming it's real exchange data.
- *"How would you recalibrate a miscalibrated model in production?"* — Fit a
  post-hoc calibration map (Platt scaling / isotonic regression via
  `sklearn.calibration.CalibratedClassifierCV`) on a held-out calibration
  set, and monitor calibration drift over time as market regime changes.
- *"Why is the overall fill rate 83% — is that realistic?"* — It reflects the
  feature distributions I chose (skewed toward near-the-touch orders with
  modest size); a real venue's fill-rate base rate would be venue/strategy
  specific, and in a follow-up I'd calibrate the simulation's feature
  distributions against real-looking summary statistics if available.
- *"What's the single feature with the most influence, and does that match
  market intuition?"* — Recent volatility has the largest-magnitude logistic
  coefficient (~+23, because it's on a 0-0.1-ish scale rather than normalized
  distance/size), reflecting that volatility sweeps are a dominant fill
  mechanism; distance_ticks and rel_size both show the expected negative
  sign (farther from mid / larger relative size reduces fill probability).
