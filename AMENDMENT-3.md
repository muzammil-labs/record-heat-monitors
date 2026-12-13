# Amendment 3: transfer correlation and trend diagnosis (13 Dec 2026, 19:45 IST)

Written before any new model is fitted. Analysis A uses only fits that already exist. Analysis B needs new fits and none has been run. What has been seen already: the AMENDMENT-2 results (R1–R3), and a per-operator-year diagnostic showing that the one-year L2 net's error on in-range hot hours was 14.2% pooled and at least 5.59% in each of the 24 operator-years. Nothing else under the variants below has been looked at.

## Analysis A: does the artificial test predict real records?

For each of the 13 three-year operator-years and each of the 5 models:

- **x (artificial).** Mean pseudo-record error over pseudo-record hours at least 2 °C past the cut-off, pooled over cut-offs k = 1…5 (the same subset as H1). Neural nets use the 3,000-step, one-seed fits in `.cache/robust3000_cut`. LightGBM, LightGBM with linear leaves and cooling-degree regression use their pseudo-record rows from `.cache/pilot2_PS.pkl`; these models do not depend on the training step count.
- **y (real).** Mean real-record error of the full-data model over that operator-year's record hours, from the 3,000-step, five-seed fits in `.cache/robust3000`.

Two pairings are computed. Pairing 1: x is raw pseudo-record error, y is raw real-record error. Pairing 2: x is excess over the size-matched control, y is the ratio of real-record error to the same model's in-range hot-hour error.

Statistics, for each pairing:

- Spearman's rho over all operator-year × model pairs (pooled; this mixes model-class and operator-year differences).
- Spearman's rho of the five models' ranks within each operator-year, and its mean over operator-years.
- 95% bootstrap intervals that resample weather events (the `weather_event` clusters of `results/events.csv`, as in the main analysis) from the real-record hours and recompute y. x is held fixed. Operator-years with no hour left in a resample are dropped from that resample.

No decision threshold is set. All results are reported.

## Analysis B: is the one-year L2 net failure a trend-feature effect?

**Hypothesis.** The one-year L2 net failure comes from extrapolating the linear time-trend feature: with a one-year training window, every test hour has a trend value outside the training range.

**Design.** Refit the L2 net and engression for all 24 one-year operator-years of AMENDMENT-2 (train Y−1, test May–September of Y), with 3,000 steps, 5 seeds and otherwise unchanged features and settings, in two variants:

- **B1:** the trend feature removed.
- **B2:** the trend feature kept, with test-time values clipped to the training maximum.

Trees and cooling-degree regression are not refitted.

**Statistic.** For each operator-year and model, the mean (over seeds) error on in-range hot hours (temperature at most R and above R − 5 °C). The summary is the median of this number over the 24 operator-years. For reference the same statistic is computed for the existing one-year fits.

**Decision rule.** The hypothesis is supported if the median in-range hot-hour error of the L2 net is below 6% in B1 or in B2. Otherwise it is not supported. Whichever way it falls, we also report real-record error for B1 and B2, and the engression results, without further decision rules.

Every result is reported whichever way it falls. This check informs a robustness paragraph and a new section of Paper 1; it does not replace any registered analysis.
