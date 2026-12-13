# Amendment 1: engression extrapolation test (13 Dec 2026)

Written before any engression model, pre-additive-noise fit or cooling-degree baseline has been trained or evaluated on these data. It adds a question to PREREGISTRATION.md and does not change anything already registered there.

## What has already been seen (disclosure)

Two exploratory pilots ran before this amendment, with LightGBM and the operators' own forecasts only:

- **Pilot A (pseudo-records).** Retraining LightGBM with training hours above a cut-off removed raises day-ahead error from 6.5% at 0–1 °C past the cut-off to 17.3% at 5+ °C. A size-matched random-removal control stays at 4.2–7.8%. Real records sit 1.5–2 points above pseudo-records at 0–2 °C.
- **Pilot B (operator forecasts).** Operators' production forecasts were harmed at records in 4 of 13 operator-years. A range check does not identify their worst-decile days (AUROC 0.50).

No result below has been seen.

## Question

Shen & Meinshausen (2024, arXiv 2307.00835, Theorem 2) prove that under a pre-additive noise model, Y = g(X + η) + βX, the engression fit recovers g up to x_max + η_max. The conditions are: strictly monotone g, symmetric noise bounded by η_max, a correctly specified model, and a univariate X. Their real-data checks use artificial quantile splits. We test whether this trust range holds at natural record temperatures.

The physical reading is that station temperature is a noisy stand-in for the area-wide temperature that drives cooling demand, so η is measured in °C.

## Models (identical features to Pilot A; trained on years Y−3..Y−1)

1. LightGBM (registered)
2. LightGBM with linear trees
3. MLP trained with L2 loss, same architecture as model 4
4. Engression (official Python package, energy-score loss)
5. Cooling-degree regression: piecewise-linear in temperature with a fitted balance point, plus calendar terms
6. Explicit univariate pre-additive noise model on calendar-adjusted demand: y = g(T + h(ε)) + βT, energy-score loss. This gives η̂_max = h̃(0.975) in °C, from training data only.

Neural models use 3 seeds.

## Hypotheses and decision rules

**H1 (pseudo-records).** The "excess error" of a model is its MAPE minus the size-matched control's MAPE, per °C-past-cut-off bin. At 2–5 °C past the cut-off, engression's excess error is at least 30% lower than both LightGBM's and the L2-MLP's.

**H2 (real records, trust boundary).** Let Δ* = η̂_max. This is fixed per operator-year from training data and written to `results/delta_star.csv` before any real-record error is computed. On real records, engression's error is not more than 1.2× its in-range hot-hour error for Δ ≤ Δ*, and rises beyond Δ*. The breakpoint is estimated by a segmented fit over pooled record hours, and the prediction counts as confirmed if the breakpoint falls within ±1 °C of the median Δ*.

**H3 (natural vs artificial).** Engression's advantage over LightGBM on real records is compared with its advantage on pseudo-records at matched Δ.

**Kill rule.** If engression does not beat the cooling-degree regression on pseudo-records at 2–5 °C, the engression framing is dropped and the paper reverts to the pseudo-record stress test.

## Statistics

- Intervals come from a bootstrap that resamples weather events (14 distinct events). The effective sample is reported as 14.
- Leave-one-event-out estimates are given for H2 and H3.
- The 2021 Pacific Northwest heat dome is reported both included and excluded.
- Every result is reported whichever way it falls.
