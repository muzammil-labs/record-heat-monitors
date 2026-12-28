# Do artificial extrapolation tests predict performance at record heat and cold? A pre-registered check on 12 US grid operators

Mohammed Muzammil, Lords Institute of Engineering and Technology, Hyderabad (mohdmuzammil.dev@gmail.com). Preprint, version 3.11, 28 Dec 2026. Not peer reviewed. Every number below is taken from `results/paper1_numbers_v2.csv` (trust ranges: `results/delta_star*.csv`) (Section 5.4: `results/paper1_numbers_window.csv`; Section 5.5 and the trend paragraph in 5.4: `results/paper1_numbers_diag.csv`; Table 2 intervals, the in-range baseline in 5.5, the leave-one-operator-out values, raw pseudo-record errors and the no-dome H2 fit: `results/paper1_numbers_extra.csv`) (tree and cooling-degree pseudo-record rows from `results/paper1_numbers.csv`) (Section 5.6, the trend-free paragraph in 5.4 and the three-seed paragraph in 5.5, all ratios in Table 5 and the trend-free paragraph (section Z), the ratio definitions and the engression–L2 net orderings and the seed-noise ceiling (section Y): `results/paper1_numbers_amend4.csv`) (the Winter Storm Uri sensitivity analysis in 5.6: `results/paper1_numbers_amend5.csv`).

## Abstract

Electricity demand forecasts matter most on days hotter or colder than any in the model's training data. Extrapolation is usually checked artificially, by holding out the most extreme part of the training range. We test, with a pre-registered protocol and five public amendments, whether that check predicts how models behave at real records.

We use hourly EIA-930 demand for 12 US grid operators (2018–2024), NOAA station temperature and each operator's own day-ahead forecast. With a three-year training window there are 175 record-heat hours from 14 weather events and, after two pre-specified load-shedding windows are excluded, 182 record-cold hours from 8 events. We compare LightGBM, LightGBM with linear leaves, a cooling-degree regression, a neural net trained with squared error (the L2 net) and engression, whose extrapolation range is proven for a univariate pre-additive noise model.

The artificial check reliably flags the model class that fails. At record heat LightGBM's error is more than twice its in-range level (10.6% against 4.5%), while the L2 net's is unchanged (3.9% against 3.9%). At record cold LightGBM's error is 1.77 times its in-range level and the L2 net's 1.20 times. The pattern holds with a two-year window, without the time-trend input, and for LightGBM's ratio with a one-year window.

Beyond that, we could not establish that the check adds anything. Averaged over three seeds, its ranking of the five models agrees with the real-record ranking at a mean within-operator-year Spearman correlation of 0.60, against 0.42 for ranking by ordinary in-range error; the joint-bootstrap interval for the difference, [−0.05, 0.31], includes zero. Among the four non-tree models it was no better than in-range error (0.29 against 0.45, difference not established), and choosing a model by it did not reliably beat always using the L2 net. At cold the registered transfer rule was met (0.80 against 0.73), but the joint interval for that difference also includes zero. Scoring extrapolation as excess error over a size-matched control, the usual way to isolate it, lowers agreement further at both heat and cold.

Engression's theory-derived trust range (median 6.0 °C) was not confirmed. With one-year training, the L2 net failed even on ordinary days because of its time-trend input; removing the input fixed it.

## 1. Introduction

Grid operators need accurate forecasts most when temperatures break records, which is exactly when the forecasting model has never seen comparable inputs. Tree ensembles predict a constant beyond their training range. Neural nets and parametric models can continue a trend. Methods built for extrapolation claim more: engression (Shen & Meinshausen, 2024) proves that, under a pre-additive noise model, it recovers the true function up to a known distance past the training maximum.

Such claims are almost always tested artificially, by training on the cooler part of the data and testing on the hotter part. The real-data experiments of Shen & Meinshausen (2024) split the data at quantiles of a predictor. An artificial split differs from a real record. Real record heat arrives with multi-day persistence, warm nights, conservation appeals and stressed supply, and none of these appear in an ordinary hot hour held out from a normal summer. Studies of image classifiers found that robustness to synthetic shifts barely predicts robustness to natural ones (Taori et al., 2020). Whether this holds for regression extrapolation in forecasting has rarely been tested.

We test it on real record heat in grid demand. Our contributions:

1. A matched design that compares pseudo-records with real records at the same distance past the training maximum, with a size-matched control to separate extrapolation from the loss of training data.
2. A pre-registered measure of transfer, at heat and at cold. The artificial test reliably identifies the model that fails at records (LightGBM with constant leaves). Beyond that its advantage over ordinary in-range accuracy is not established, and among non-tree models it was no better, consistent with the "accuracy on the line" pattern (Miller et al., 2021).
3. Evidence that the metric decides finer comparisons. Control-adjusted scoring transfers less well than raw error at heat and at cold, and the order of engression and the L2 net changes with the seed, the averaging and the trend input.
4. A pre-registered test of whether a trust range derived from the univariate model of the engression theorem marks where engression's error rises at natural extremes. It was not confirmed, with one weather event beyond 2.2 °C.
5. A second input to check. With one-year training windows, the L2 net failed far from any record heat because of its time-trend input, and removing the input fixed it. The trend was also outside its training range with the longer windows, which did not fail, so the cause may be the overlap of trend and season within one training year rather than extrapolation in time.
6. A public record of the whole process, including failed rules, and a benchmark of 20 record-heat excursions across 11 operators plus cold-record hours for 14 operator-years, with code.

## 2. Related work

**Records relative to the training period.** Zhang, Fischer, Zscheischler & Engelke (2026, Science Advances) define records against the training period of AI weather models. They show that these models underestimate record-breaking extremes more as the exceedance grows, while physics-based models do not. We apply the same idea of a record to demand forecasting and add an artificial-versus-real comparison.

**Artificial versus natural shift.** Taori et al. (2020) showed that robustness to synthetic corruptions predicts little about natural distribution shift in image classification. Vegur & Bhasme (2026, arXiv 2612.05740) found that synthetic corruptions understate real shift for conformal coverage in segmentation. Lawal et al. (2026, arXiv 2610.35356) evaluated uncertainty methods for engineering regression on a ladder of artificial shifts. Under hard shift they detected no systematic difference in method ranks, and gains on source validation did not predict hard-shift improvement (Spearman 0.04). We ask the analogous question for point forecasts, with natural extremes rather than constructed splits as the test (Section 5.5). Li et al. (2025) found, for materials property prediction, that many heuristically defined out-of-distribution tests are not truly difficult and bias conclusions about generalization.

**Predicting performance under shift.** Miller et al. (2021) found that out-of-distribution accuracy is often strongly correlated with in-distribution accuracy across models. Baek et al. (2022) noted that this does not hold everywhere and proposed agreement between models as a label-free predictor. Our in-range baseline is the regression analogue of in-distribution accuracy, and we ask whether a purpose-built artificial test adds to it.

**Load forecasting under extreme heat.** Lu et al. (2026, Nature Communications) benchmark load forecasting under heat and cold waves, but do not compare artificial and natural extrapolation. Hong & Fan (2016) review probabilistic load forecasting.

**Extrapolation methods.** Engression (Shen & Meinshausen, 2024) has been applied to time-series forecasting (Chakraborty et al., 2026), but its trust range had not been tested at natural extremes. Linear-leaf gradient boosting (Shi et al., 2019) extrapolates linearly within its last leaf. LightGBM (Ke et al., 2017) is a standard tool in load forecasting. In spatial modelling, Meyer & Pebesma (2021) define an area of applicability from a dissimilarity index on the training data, within which cross-validation error holds; engression's trust range plays a similar role here, and we did not compare the two.

## 3. Data

**Demand and operator forecasts.** EIA-930 hourly balancing-authority data, 2018–2024 (U.S. Energy Information Administration, Hourly Electric Grid Monitor, accessed 12 Dec 2026). Operators: BPAT, PGE, SCL, PACW, ERCO, CISO, AZPS, SRP, NEVP, PNM, DUK and FPL.
- We drop hours flagged as imputed, hours with non-positive demand, and hours outside 0.3–3 times the operator's 30-day rolling median, which removes 0.21% of hours.
- Known faults remain: the CISO hour offset, and battery charging counted in demand.
- Each operator's published day-ahead forecast is kept as a comparison.

**Temperature.** Hourly NOAA observations via Meteostat, from one station per operator, or the mean of several for CISO (Sacramento and Fresno) and ERCO (Dallas, Houston and Austin). We remove values outside −40 to 55 °C and jumps greater than 10 °C in an hour.

**Records.** For test year Y, the record R is the maximum hourly temperature over years Y−3 to Y−1. A record hour is any May–September hour of year Y hotter than R.
- There are 175 record hours across 13 operator-years. FPL had none.
- We group excursions into 20 events, which reduce to 14 weather events once operators sharing one heat wave are merged.
- The 2021 heat dome supplies 85 of the 175 hours and every hour beyond 2.2 °C past the record.

## 4. Methods

**Task and features.** Day-ahead hourly demand, trained on years Y−3 to Y−1. Features: temperature, humidity, three hourly lags of temperature, the day's maximum temperature, hour, weekday, month, US federal holidays, demand lagged 48 h and 168 h, and a linear time trend.

**Models.**
- LightGBM: 400 trees, 31 leaves.
- LightGBM with linear leaves: 250 trees, 15 leaves.
- Cooling-degree regression: hinges above and below a grid-searched balance point (so it also has a heating-degree term, which matters for cold records), plus humidity × cooling-degree, calendar dummies, the two demand lags and the trend. Fitted by least squares. We keep the name used in the pre-registration.
- L2 neural net: three layers of 100 units with batch norm. Adam, learning rate 1e-3, batch 1,024, 3,000 steps.
- Engression: the official package (version 1.1.0) with the same architecture and optimiser, and the energy-score loss (Gneiting & Raftery, 2007).

Neural results are averaged over five seeds for real records. Heat pseudo-records used one seed in the main analysis (Amendment 1 planned three; see Section 7); Amendment 4 added two more for cut-offs of 2–5 °C (Section 5.5). Cold pseudo-records use one seed.

**Pseudo-records.** For each cut-off c = R − k, with k = 1, …, 5 °C:
- we remove every training day whose maximum exceeds c and retrain;
- we test on the year-Y hours where c < temperature ≤ R;
- excess error is the model's error minus the error of the same model trained on a random sample of training hours of equal size.

The control removes the effect of having less data. It is drawn only from training years, so no test hour enters it.

**Real records.** Full-data models are scored on the record hours. In-range hours are those within 5 °C of the record on the inside (hot hours within 5 °C below R; for cold, within 5 °C above the record minimum).

**Ratios.** A ratio is the mean, over record hours, of each hour's error divided by the same model's mean in-range error in that operator-year. Dividing pooled record error by pooled in-range error instead gives, for the main three-year fits, 2.35 for LightGBM and 1.01 for the L2 net (against 2.07 and 1.03); every registered rule that uses a ratio has the same outcome under both definitions.

**Uncertainty.**
- Real records: a bootstrap over weather events.
- Pseudo-records: a bootstrap over operator-days.
- Heat dome: leave-one-operator-out estimates, because it is a single event and admits no interval.

**Engression's trust range.** Theorem 2 of Shen & Meinshausen (2024) recovers the true function up to R + η_max when X is univariate, the function is strictly monotone, and the noise added to X is symmetric and bounded by η_max. To estimate it:
- we fitted a univariate pre-additive noise model of calendar-adjusted log demand on temperature, using training data only;
- we took δ* = the fitted noise at its 0.975 quantile, in °C;
- the values were written to `results/delta_star.csv` before any real-record error was computed. The file was committed together with the results, so this order is not publicly verifiable.

The median δ* is 5.97 °C (range 4.74–6.89). Our engression model uses all features, so the theorem applies only by analogy.

**Pre-registration.**
- The original protocol (commit 4424c1c) studied label-free harm monitors.
- Two exploratory pilots, with LightGBM and the operator forecasts, then motivated the present question.
- Amendment 1 (commit 7bf56e5) was public before any engression or cooling-degree model was fitted. It registered H1–H3 and a kill rule (Table 1).
- Amendment 2 (commit 37b8bf0) registered the shorter-window robustness check (R1–R3, Section 5.4) before any fit under those windows.
- Amendment 3 (commit 5d5e636) registered the transfer correlation (Section 5.5) and the trend diagnosis (Section 5.4) before any new fit.
- Amendment 4 (commit d990d31) registered cold records (Section 5.6), the trend-free refit (Section 5.4) and the extra pseudo-record seeds (Section 5.5) before any of those fits. Only the temperatures of the cold-record candidates had been looked at.
- Amendment 5 (commit 34203ed) registered a sensitivity analysis of Winter Storm Uri with ERCOT's estimated load without load shed (Section 5.6). It was written before the ERCOT file was opened; only the file's layout was inspected before any error was computed.

## 5. Results

**Table 1. Status of the pre-registered hypotheses (Amendment 1).**

| Hypothesis | Prediction | Outcome |
|---|---|---|
| Kill rule | Engression beats cooling-degree on pseudo-records at 2–5 °C | Not triggered: better by 3.46 points [3.23, 3.69] |
| H1 | Engression's pseudo-record excess at 2–5 °C at least 30% below both LightGBM and the L2 net | Met on the registered metric with the first seed (−0.56 against +7.53 and +0.11) and with three seeds (−0.16 against +0.36 for the L2 net). The first, 800-step run did not meet it against the L2 net (Section 7). Degenerate against the L2 net, whose excess is near zero; in raw error engression is not better (5.1). |
| H2 | Engression's real-record error flat (≤1.2× in-range) up to δ*, median 5.97 °C; breakpoint within ±1 °C of δ* | Not confirmed. First run (800 steps): break at 4.25 °C, outside ±1 °C. Rerun at 3,000 steps after seeing this: 5.75 °C, interval 0–5.75 °C, one event beyond 2.2 °C (5.3). |
| H3 | Engression's advantage over LightGBM, compared between real records and pseudo-records (no direction registered) | Registered without a direction. Engression leads LightGBM by 8.09 points in pseudo-record excess (+7.53 against −0.56) and by 6.05 points in raw real-record error (10.59 against 4.54); the metrics differ, so this is descriptive. |

### 5.1 Pseudo-records

Excess error at 2–5 °C past the cut-off (2,162 hours, 287 operator-days). Neural nets: 3,000 steps, one seed. Brackets give 95% bootstrap intervals over operator-days.

| Model | Excess error (points) | Notes |
|---|---|---|
| LightGBM | +7.53 [7.30, 7.77] | Rises from +2.55 at 0–1 °C to +9.38 at 4–5 °C |
| Cooling-degree regression | +2.90 [2.72, 3.09] | |
| LightGBM, linear leaves | +1.06 [0.80, 1.31] | |
| L2 net | +0.11 [−0.09, 0.32] | |
| Engression | −0.56 [−0.72, −0.40] | |

**The metric matters.** Measured as excess over a size-matched control, engression extrapolates 0.67 points better than the L2 net [0.41, 0.96]. That advantage comes from its control, not its cut-off model. Engression's raw pseudo-record error rises from 3.91% at 0–1 °C to 4.33% at 4–5 °C, while the L2 net's stays at 3.82–3.98%. In raw error the two are tied up to 3 °C past the cut-off, and the L2 net is better by 0.35 points beyond it.

![Forecast error at pseudo-records and real records](../results/paper1_figure1.png)

**Figure 1.** Forecast error against distance past the training range. (a) Pseudo-records: hours between a removed cut-off and the training maximum. (b) Real records: hours hotter than the training maximum. The grey band spans the five models' in-range hot-hour error. The dashed line marks engression's trust range, fitted from training data before testing. Numbers above panel b count the weather events behind each point: beyond 2.2 °C there is one, the 2021 heat dome. In panel b, the labels of the L2 net and linear-leaf LightGBM are nudged apart for legibility.

### 5.2 Real records

**Table 2. Mean absolute percentage error on real record hours.** Neural models use 3,000 steps and are averaged over 5 seeds. Brackets give 95% bootstrap intervals over weather events.

| Model | All 175 h (14 events) | Outside the dome, 90 h (13 events, ≤2.2 °C) | Heat dome, 85 h (1 event, ≤8.9 °C) | In-range hot hours |
|---|---|---|---|---|
| LightGBM | 10.59 [7.35, 12.09] | 8.34 | 12.97 | 4.50 |
| LightGBM, linear leaves | 5.23 [2.81, 6.30] | 4.37 | 6.14 | 4.27 |
| Cooling-degree regression | 6.99 [3.36, 8.78] | 4.23 | 9.91 | 4.30 |
| L2 net | **3.89** [2.98, 4.27] | 3.41 | **4.40** | 3.85 |
| Engression | 4.54 [3.11, 5.12] | 3.71 | 5.42 | 4.03 |
| Operator's own forecast* | 4.95 [1.44, 6.41] | 3.10 | 6.91 | 3.23 |

\*The operators forecast with predicted temperature. Our models use observed temperature, which advantages them, so the operator column is context, not a fair comparison.

Three results stand out:

- **The coarse ranking transfers.** LightGBM's error at real records is 2.07 times its in-range level. The L2 net's is 1.03 times.
- **The L2 net is the most accurate model in the heat dome whichever operator is left out.** In each of the four leave-one-operator-out estimates, its dome error (3.97% to 4.65%) is below every other model's in the same estimate, by 0.46 to 1.48 points over the next best.
- **The linear-leaf trees' advantage is only relative.** Their dome error ratio (1.08) is as low as the L2 net's (1.10), but only because their in-range error starts higher. In absolute terms they sit behind both neural nets.

### 5.3 Engression at real records

**Against the L2 net.** Engression's error at real records is 4.54%, against the L2 net's 3.89%. In the heat dome it is 5.42% against 4.40%, a ratio of 1.68 against 1.10 (ratios are averaged over hours, each hour divided by its operator-year's in-range error, so they differ from the ratio of the pooled errors). Engression is better at only one of the four dome operators (SCL). It is also more seed-sensitive: at AZPS 2023, record-hour error ranged from 0.6% to 6.6% across five seeds.

The raw gap (L2 net error minus engression error) at matched distance:

| °C past the maximum | Pseudo-records | Real records |
|---|---|---|
| 0–1 | +0.01 | −0.38 |
| 1–2 | +0.11 | +0.09 |
| 2–3 | −0.05 | −0.19 |
| 3–6 (pseudo-records reach at most 5) | −0.35 | −0.67 |
| 6+ | (none: cut-offs stop at 5 °C) | −2.41 |

Real records do not reverse the ranking. They widen a gap that pseudo-records already hint at.

**H2, the trust range.** A segmented fit of engression's error ratio against distance past the record finds:

- a flat stretch at 1.06× its in-range error;
- a break at 5.75 °C;
- a slope of 1.04 per °C after the break.

The pre-registered δ* had a median of 5.97 °C, so this point estimate falls within ±1 °C. The bootstrap 95% interval over weather events spans 0–5.75 °C, and every hour beyond 2.2 °C past the record belongs to one weather event.

Our first run of the registered test used 800 training steps (Amendment 1 fixes no step count) and gave a break at 4.25 °C, outside ±1 °C. We re-ran all neural models at 3,000 steps after seeing this, so the 5.75 °C result is post hoc and H2 is not confirmed. With the heat dome excluded, as Amendment 1 requires, record hours reach only 2.2 °C past the record and the segmented fit puts the break at 1.00 °C, which says little about a 6 °C trust range.

### 5.4 Robustness: shorter training windows

With a three-year window, every hour beyond 2.2 °C past the record comes from the 2021 heat dome. Amendment 2 (written before any model was fitted under these windows) repeats the real-record analysis with one- and two-year training windows for all 12 operators, which adds record hours from other regions. Models, settings and seeds are unchanged. Weather events are clustered by region, with days at most two days apart forming one event, and intervals resample events. This section informs the analysis above; it does not replace it.

**Table 3. Real-record error (%) with shorter training windows.** Neural models are averaged over 5 seeds. Brackets give 95% bootstrap intervals over weather events. "Ratio" is the mean, over real-record hours, of each hour's LightGBM error divided by its in-range hot-hour error. Source: `results/paper1_numbers_window.csv`.

| | W = 1 year | W = 2 years |
|---|---|---|
| Operator-years with record hours | 24 | 16 |
| Record hours (weather events) | 476 (30) | 213 (18) |
| Hours more than 2 °C past the record (events) | 108 (8) | 76 (4) |
| Largest excess outside the heat dome | 3.5 °C | 2.7 °C |
| LightGBM | 9.01 [7.14, 11.11] | 10.66 [7.20, 12.68] |
| LightGBM, linear leaves | 6.77 [3.59, 10.51] | 7.55 [3.65, 9.76] |
| Cooling-degree regression | 6.46 [4.97, 8.08] | 6.79 [3.61, 8.89] |
| L2 net | 14.24 [10.84, 18.07] | 4.82 [4.17, 5.67] |
| Engression | 7.07 [6.04, 8.76] | 4.41 [3.12, 5.23] |
| Operator's own forecast | 3.61 [2.09, 5.17] | 4.87 [1.63, 6.37] |
| LightGBM ratio to in-range error | 2.01 | 1.91 |
| L2 net minus engression, hours >2 °C past record | +10.32 | −1.02 |
| The same, heat dome excluded | +7.28 | +0.64 |
| Segmented break in engression's error ratio (°C) | 2.50 [0, 3.25] | 5.75 [0, 6.50] |
| Median trust range δ* (°C) | 6.05 | 6.00 |

**R1 (coarse ranking).** At two years, the L2 net beats LightGBM (4.82% against 10.66%) and LightGBM's ratio is 1.91, so R1 holds. At one year, LightGBM's ratio is 2.01 but the L2 net is worse than LightGBM (14.24% against 9.01%), so R1 fails as written. The L2 net's one-year error is high on in-range hot hours too (14.2% pooled over hours; analysis B below reports the median over operator-years), and its error ratio to in-range hours is 0.97, so the failure is a general fit problem at one year of training and not a record effect. We test its cause below.

**R2 (engression against the L2 net beyond 2 °C).** The L2 net's raw error minus engression's, pooled over hours more than 2 °C past the record, is +10.32 [3.58, 13.89] points at one year and +7.28 [2.64, 17.03] without the heat dome, so engression is ahead there, but this reflects the L2 net's general failure at one year. At two years it is −1.02 [−1.41, 1.98] with the heat dome and +0.64 [−2.48, 2.37] without it (10 hours, 3 events). The two-year interval spans zero both ways, so R2 is not settled.

**R3 (trust range).** At one year the breakpoint is 2.50 °C, 3.55 °C below the median δ* of 6.05 °C and outside the registered ±1 °C. At two years it is 5.75 °C against 6.00 °C, inside ±1 °C, but its bootstrap interval includes 0. By the rule fixed in Amendment 2, R3 is not met at either window. Without the heat dome the break is at 0.25 °C (one year) and 2.25 °C (two years), so the two-year 5.75 °C break comes from the same 2021 event and is not an independent replication.

**The one-year failure (Amendment 3, analysis B).** To test whether the one-year L2 net fails because the linear time-trend feature always lies outside a one-year training range, we refitted the L2 net and engression for all 24 one-year operator-years (3,000 steps, 5 seeds), once with the trend feature removed (B1) and once with it clipped to its training maximum at test time (B2). The pre-set rule was that the hypothesis is supported if the L2 net's median in-range hot-hour error falls below 6% in B1 or B2. The median over operator-years of the L2 net's in-range error is 17.21% in the original fits, 3.40% in B1 (range 2.38–6.21%, below 6% in 23 of 24 operator-years) and 8.10% in B2 (below 6% in 9 of 24). The hypothesis is supported through B1. Engression's median in-range error is 6.08% originally, 3.18% in B1 and 4.03% in B2. Pooled over the 476 real-record hours, the L2 net's error is 14.24% originally, 2.93% in B1 and 7.00% in B2, and engression's is 7.07%, 2.81% and 4.08%. Clipping therefore removes only part of the problem. The R1–R3 results above are for the original fits, which we leave unchanged. The practical point is that with short training windows a time-trend input can break a smooth model away from any record heat, and trees are protected by their flat extrapolation.

The coarse ranking therefore survives at two years, and at one year for LightGBM's ratio. As an exploratory comparison, the one-year L2 net without the trend input has a real-record error of 2.93%, against LightGBM's 9.01%, so the coarse ranking also holds at one year once the trend problem is removed. The comparison between engression and the L2 net, and the match to the trust range, do not replicate in a way that supports either claim.

**Three-year models without the trend input (Amendment 4, T).** To check that the main conclusions do not depend on the time-trend input, we refitted all five models for the 13 three-year operator-years without it (5 seeds for the neural models; the cooling-degree regression also lost its trend column). Pooled over the 175 real-record hours, LightGBM's error is 8.79% [6.51, 9.91], the L2 net's 3.39% [2.15, 4.01] and engression's 3.02% [1.76, 3.65]. LightGBM's ratio to its in-range error is 2.18 [1.59, 2.44]. The registered rule (L2 net below LightGBM, LightGBM ratio above 1.5) is met, so the coarse ranking does not depend on the trend input. The L2 net is below LightGBM by 5.40 points [4.13, 5.94]. Engression's error minus the L2 net's is −0.37 points [−0.66, 0.03], so the two cannot be separated; no registered rule covers this. With the trend input the order was the other way (4.54% against 3.89%), so the trend input also raised both neural nets' record error in the main three-year fits, engression's more. The L2 net's and engression's ratios are 0.93 and 0.96; the operator forecast, which does not change, has 1.27. Source: `results/paper1_numbers_amend4.csv`.

### 5.5 Does the artificial test predict real records?

The title question has so far been answered model class by model class. Amendment 3 (committed before any new fit) asks it directly. For each of the 13 three-year operator-years and each of the 5 models, we take the model's mean error on pseudo-record hours at least 2 °C past the cut-off as the artificial score, and its mean error on that operator-year's real record hours as the real score. Intervals resample weather events and recompute the real score; the artificial score is held fixed, so they understate the uncertainty on the artificial side. Source: `results/paper1_numbers_diag.csv`.

**Table 4. Rank agreement between artificial and real tests (Spearman's rho).** Pairing 1 uses raw error on both sides. Pairing 2 uses excess over the size-matched control on the artificial side and the ratio to in-range error on the real side. Three-seed values (Amendment 4) come first; the first-seed values, the analysis registered in Amendment 3, follow in each cell. "—" marks a value not computed for three seeds.

| | Pairing 1: raw vs raw (three seeds; first seed) | Pairing 2: excess vs ratio (three seeds; first seed) |
|---|---|---|
| All 65 operator-year × model pairs | 0.52; 0.56 [0.48, 0.76] | 0.14; 0.24 [0.11, 0.43] |
| Mean of within-operator-year rho (ranking the 5 models) | 0.60 [0.44, 0.73]; 0.71 [0.61, 0.80] | 0.36 [0.27, 0.54]; 0.40 [0.29, 0.56] |
| Operator-years with within-year rho ≥ 0.7 (of 13) | 8; 9 | —; 3 |
| Within-year rho, median (minimum) | —; 0.80 (−0.10) | —; 0.50 (−0.50) |

With raw errors, the artificial test ranks the five models in the same order as real records in most operator-years: the within-year rho is 0.60 on average with three seeds (8 of 13 operator-years reach 0.7) and 0.71 with the first seed alone (9 of 13). The rest of this paragraph and the next ones use the first seed, as registered; the three-seed rerun is at the end of this section. The pooled rho of 0.56 also mixes model-class differences with operator-year differences. With excess-over-control and ratio-to-in-range scores, the agreement falls to 0.40 within operator-years and 0.24 pooled, and 3 of 13 operator-years reach 0.7. The metric that isolates extrapolation therefore predicts real-record rankings worse than raw error does, which agrees with the finding of Section 5.3.

**Against an in-range baseline (exploratory, not registered).** Raw-error agreement could simply mean that a model that is accurate in a given summer is accurate on that summer's record hours too. To check, we ranked the five models by their full-data error on in-range hot hours of the test year instead. That ranking agrees with real-record ranks at a mean within-operator-year rho of 0.42 [0.30, 0.61] (pooled 0.50), and reaches 0.7 in 2 of 13 operator-years. The pseudo-record ranking is ahead by 0.29 [0.14, 0.34]. In a regression of real-record rank on both rankings, the coefficient on pseudo-record rank is 0.68 and on in-range rank 0.06. With the first seed, the artificial test therefore appears to carry information that ordinary hot-hour accuracy does not. The next paragraphs and the three-seed rerun qualify this.

**Joint uncertainty and a null.** The intervals above hold the artificial and in-range scores fixed. Resampling all three sources together (weather events for real records, operator-days for pseudo-records and test days for in-range hours; 400 draws) widens them: the pseudo-record agreement is 0.71 [0.52, 0.78], the in-range agreement 0.42 [0.23, 0.63], and the difference 0.29 [0.04, 0.39], which still excludes zero. Permuting the model labels of the artificial score within each operator-year gives a null mean of 0.00, and none of 5,000 permutations reached the observed 0.71. This null is weak, because LightGBM is last on both tests in almost every operator-year.

**Without LightGBM.** With LightGBM removed, the four remaining models give a mean within-operator-year rho of 0.49 [0.35, 0.67] for the pseudo-record ranking and 0.45 [0.26, 0.74] for the in-range ranking; the difference, 0.05 [−0.15, 0.16], includes zero. Both beat a fixed ordering taken from the other operator-years' pseudo-record errors (0.20 [−0.03, 0.47]; the pseudo-record ranking is ahead of it by 0.29 [0.07, 0.48]), and 5 of 5,000 label permutations reach 0.49. The pseudo-record test therefore carries operator-year-specific information about the smooth models, but no more than ordinary hot-hour accuracy does; its advantage over in-range accuracy comes from identifying LightGBM. The order of engression and the L2 net depends on how errors are averaged. Averaged over operator-years, engression is ahead on pseudo-records (4.25% against 4.65%) and behind at real records (4.07% against 3.43%). Pooled over pseudo-record hours, the L2 net is ahead with the first seed (3.94% against 4.12%), and the two are level with three seeds (4.15% against 4.16%).

**Choosing a model.** A utility would use the test to pick one model. Averaged over operator-years (not pooled over hours as in Table 2), picking, in each operator-year, the model with the lowest pseudo-record raw error gives a mean real-record error of 3.35%, 1.11 points above the best model in hindsight (2.25%), and picks the best model in 5 of 13 operator-years. Picking by in-range error gives 3.48% (1.24 points), and always using the L2 net gives 3.43% (1.18). Picking by excess over the control gives 4.57% (2.32 points). With the first seed, then, the artificial test in raw error chooses about as well as in-range error or always using the L2 net; with three seeds it chooses worse than both (see below). Scored as excess over a control, it is a poor rule. Each operator-year ranks only five models, so a single operator-year's rho is noisy.

**Three pseudo-record seeds (Amendment 4, S).** The neural models had one seed in the pseudo-record runs. We added seeds 1 and 2 (cut-off and control models, cut-offs 2–5 °C) and averaged each hour's error over the three seeds. The mean within-operator-year rho for raw errors falls from 0.71 to 0.60 [0.44, 0.73], exactly the registered threshold of 0.6 (7.8/13). The in-range baseline stays at 0.42, so the difference is 0.18: [0.00, 0.25] with events resampled, and [−0.05, 0.31] under the joint bootstrap, which includes zero. The registered rule for calling the transfer result robust to seeds needs both conditions, so it is not met. The three single-seed runs give 0.71, 0.58 and 0.59, so the first seed was the most favourable. With the three-seed average, 8 of 13 operator-years reach 0.7 (9 before), pairing 2 falls to 0.36 [0.27, 0.54], and the pooled rhos are 0.52 and 0.14. Without LightGBM the pseudo-record ranking agrees at 0.29 and the in-range ranking at 0.45, so among the smooth models the artificial test was no better than ordinary hot-hour accuracy; the difference's interval [−0.48, 0.08] includes zero. Selecting by three-seed pseudo-record error gives a mean real-record error of 3.60% (1.36 points above the best model), worse than always using the L2 net (3.43%) or choosing by in-range error (3.48%), and picks the best model in 6 of 13 operator-years. The three-seed H1 excess is +0.36 for the L2 net and −0.16 for engression (before: +0.11 and −0.56); both meet H1's rule, and Table 1 gives both. Our reading is that the artificial test ranks model classes reliably, does not help choose among smooth models, and has no established edge over in-range accuracy. The joint interval bounds that edge: on this scale it is at most 0.31 for the five models. As an exploratory power statement, given the joint bootstrap's spread, only an edge over in-range accuracy of about 0.27 or more (five models; 0.40 without LightGBM) could have been detected with this design at 80% power and the 5% level; at cold the figure is 0.43. Smaller edges cannot be ruled out. Source: `results/paper1_numbers_amend4.csv`.

**How much of the gap is seed noise? (exploratory.)** Seed noise limits how well any two rankings can agree. For each operator-year we ranked the models with one neural seed and again with another, and took the mean within-operator-year rho between the two rankings (the test-retest reliability). For five models it is 0.87 for pseudo-records (three seed pairs) and 0.83 for real records (ten seed pairs), which puts an approximate ceiling of about 0.85 (the square root of the product, a classical attenuation bound applied heuristically to rankings of five models) on the agreement between the two tests. Without LightGBM the reliabilities are 0.74 and 0.71 and the ceiling is 0.72; two of those four models are deterministic, which props up the reliability. The observed agreements, 0.60 and 0.29, lie well below these ceilings, so seed noise in the neural nets does not explain the weak transfer. The ceilings use single seeds, while the observed values average three and five seeds, so the ceilings for the observed values are higher still and the gaps larger. This check covers seed noise only; the sampling of hours and weather events adds noise it does not measure. The same check shows why the order of engression and the L2 net is unstable: it flips between two seeds in 41% of operator-year and seed-pair cases for pseudo-records and 45% for real records, and engression has the lower error in between 46% and 69% of operator-years depending on the pseudo-record seed (31% to 62% for real records). Source: `results/paper1_numbers_amend4.csv` (section Y).

### 5.6 Cold records

Amendment 4 repeats the analysis for cold extremes. A cold-record hour is a January, February or December hour colder than the coldest hour in the three training years; 14 operator-years have any. Measured demand during rotating outages understates true demand, so two windows were fixed in advance and are excluded from the primary analysis: ERCO 15–18 February 2021 and DUK 24 December 2022. This removes every record hour of Winter Storm Uri (ERCO 2021 has none left) and 11 of the 23 record hours of Winter Storm Elliott (DUK 2022, 12 left). The primary sample is 182 record hours from 8 weather events, of which 9 hours are more than 2 °C past the record, and 1,553 in-range cold hours (within 5 °C of the record). Source: `results/paper1_numbers_amend4.csv`.

**Table 5. Mean absolute percentage error at cold-record hours, primary analysis.** Neural models use 3,000 steps and 5 seeds. Brackets give 95% bootstrap intervals over weather events. "Ratio" is the mean, over cold-record hours, of each hour's error divided by the operator-year's in-range cold error. The last column keeps the load-shedding windows.

| Model | Cold-record error (%) | In-range cold error (%) | Ratio | Error with shed windows (%) |
|---|---|---|---|---|
| LightGBM | 9.59 [7.90, 13.03] | 5.05 | 1.77 [1.54, 2.13] | 11.78 [8.47, 18.12] |
| LightGBM linear leaves | 7.32 [6.38, 8.73] | 4.50 | 1.56 [1.47, 1.68] | 12.73 [6.80, 29.42] |
| Cooling-degree regression | 9.01 [7.75, 10.86] | 5.38 | 1.62 [1.30, 1.89] | 12.22 [8.27, 21.22] |
| L2 net | 5.51 [3.96, 6.83] | 4.41 | 1.20 [0.93, 1.43] | 10.67 [4.66, 26.43] |
| Engression | 4.67 [3.68, 5.18] | 3.80 | 1.17 [1.01, 1.31] | 10.68 [4.24, 30.07] |
| Operator forecast | 3.75 [3.09, 4.54] | 3.19 | 1.34 [0.88, 1.53] | 9.53 [3.42, 27.79] |

**C1 (coarse ranking): supported.** The L2 net's cold-record error is 4.08 points below LightGBM's [1.76, 7.17], and LightGBM's ratio is 1.77 [1.54, 2.13]. As in the heat results, trees lose most; the operator's own forecast is more accurate than every fitted model here (3.75%). With the shed windows kept, every error rises and the intervals become too wide to separate the models: the L2 net's error minus LightGBM's is −1.11 points [−7.67, 10.32], and LightGBM's ratio is 1.74 [1.34, 2.17].

**C2 (transfer): met as written, with a thin margin.** Nine operator-years have at least 5 cold-record hours. The mean within-operator-year rho between pseudo-cold-record error and real cold-record error is 0.80 [0.76, 0.90], and 6 of the 9 reach 0.7. The in-range baseline is 0.73 [0.69, 0.83]. The difference of 0.07 has an interval of [0.00, 0.13] with events resampled and [−0.13, 0.47] under the joint bootstrap. Without LightGBM the values are 0.76 and 0.71 (difference 0.04, joint [−0.23, 0.43]). Six of the nine operator-years come from two shared weather events (BPAT and PGE in December 2022; BPAT, PGE, PACW and SCL in January 2024), so there are fewer independent units than nine. Pseudo-cold-records use one neural seed, as registered; in the heat analysis the first seed was the most favourable of three, so these values may be optimistic.

**C3 (metric): supported.** Pairing 2 (excess over control against ratio to in-range error) gives 0.67 [0.50, 0.77], below pairing 1 by 0.13 [0.03, 0.32]. The gap is smaller than for heat (0.36 against 0.60 with three seeds; 0.40 against 0.71 with the first). Cold records therefore agree with heat records on the coarse ranking and on the weakness of control-adjusted scores, and the transfer margin over in-range accuracy is not established at cold either once uncertainty on both sides is counted. With the shed windows kept (10 operator-years), C2 gives 0.81 against 0.72 (joint interval of the difference [−0.23, 0.48]) and pairing 2 gives 0.54, below pairing 1 by 0.27 [0.07, 0.60].

**Sensitivity: Winter Storm Uri with ERCOT's estimated load (Amendment 5).** ERCOT published an estimate of the load it would have served without rotating outages for 15–20 February 2021. It is a model output, so errors computed against it measure agreement with that estimate, not with true demand. We replaced EIA-930 demand with the estimate for every hour of the excluded window from the start of the file (hour-ending 01:00 on 15 February, Central time) to 23:00 on 18 February, 95 hours in all. Our code assigns each hour to the local date of its end, so the window as implemented also held the hour 23:00–24:00 on 14 February, before any load was shed; the file does not cover it and it stays excluded, as in the primary analysis (Section 7). The file has no actual-load column, so the scale check of Amendment 5 does not apply and the estimate is used unscaled. Two exploratory checks show that the estimate sits above measured demand by more than the reported load shed: over the replaced hours the median of the estimate divided by EIA-930 demand plus the hourly mean of ERCOT's reported load shed is 1.12, and after rotating outages had ended (18 February 12:00 to 20 February, 37 hours, most of them after the window) the estimate is still a median 15.4% above EIA-930 demand. The estimate therefore includes load that went unserved for reasons other than rotating outages, or is defined differently. This offset is two to three times the models' typical in-range errors, so at ERCO 2021 hours the errors largely reflect how high each model predicts rather than how well it forecasts. The stored predictions are reused and no model is refitted. ERCO 2021 then contributes 28 record hours (20 of them more than 2 °C past the record) in one weather event, giving 210 record hours from 9 events and 29 hours more than 2 °C past the record. C1 is unchanged in direction: the L2 net's error is 5.20 points below LightGBM's [2.22, 10.03], LightGBM's error is 10.84% [8.33, 16.03] and its ratio is 1.75 [1.56, 2.02]; the L2 net has 5.64%, engression 4.62% and the operator forecast 3.72%. For C2, ten operator-years qualify; the mean within-operator-year rho is 0.81 [0.77, 0.90] against 0.75 [0.70, 0.84] for the in-range baseline, a difference of 0.06 ([0.00, 0.13] with events resampled, [−0.13, 0.48] under the joint bootstrap), and 7 of 10 reach 0.7. Without LightGBM the values are 0.76 and 0.72 (difference 0.04, joint interval [−0.23, 0.45]). For C3, pairing 2 gives 0.68 [0.55, 0.77], below pairing 1 by 0.13 [0.03, 0.30]. ERCO 2021 adds 28 of 210 hours and 1 of 10 operator-years, so it could not have changed much, and it did not: trees lose most, and the artificial test's edge over in-range accuracy stays small and not established. These values are descriptive; no new decision rule was registered. Source: `results/paper1_numbers_amend5.csv`.

## 6. Discussion

**What the artificial test is good for.** It identifies the model class that cannot extrapolate. LightGBM with constant leaves predicts a constant beyond its training range and loses badly at real records: at heat with every window length we tried and with or without the trend input, and at cold. That result is robust. The other models lose less. At heat with three years of training their mean error ratios stay between 1.01 and 1.36. At cold only the two neural nets stay close to their in-range error (ratios 1.17 and 1.20); LightGBM with linear leaves and the cooling-degree regression reach 1.56 and 1.62, not far below LightGBM's 1.77. Beyond flagging LightGBM, the test added little that we could detect. With three pseudo-record seeds its ranking of the five models agrees with real records at 0.60, against 0.42 for in-range accuracy, and the joint interval for the difference includes zero. Among the four non-tree models it agrees at 0.29, against 0.45. As a rule for choosing one model it did not reliably beat always using the L2 net (3.60% against 3.43% with three seeds; 3.35% with the first seed alone). At cold the five-model comparison looks similar (0.80 against 0.73, a difference not established), while among the smooth models the artificial test was slightly ahead (0.76 against 0.71, also not established). These results are consistent with the "accuracy on the line" pattern (Miller et al., 2021): once the structurally failing model is set aside, ordinary in-range accuracy told us about as much about record behaviour as the purpose-built test. Our pseudo-record hours come from the test year itself; a utility would run the test on past years, which we did not do (Section 7).

**Where it needs care.** Excess error over a size-matched control is the natural way to isolate extrapolation, yet it predicted real-record rankings worse than raw error did, at heat (0.36 against 0.60 with three seeds) and at cold (0.67 against 0.80). It rewarded engression partly because engression's control model was worse, not because its extrapolation was better. Which of engression and the L2 net is ahead in raw error depends on the seed, the way errors are averaged and the trend input (Sections 5.4 and 5.5), so we draw no conclusion between them. We suggest reporting raw error alongside any control-adjusted score when extrapolation methods are compared on artificial splits.

**Seeds.** The first pseudo-record seed was the most favourable of three (0.71 against 0.58 and 0.59). A single-seed artificial test can overstate transfer, so seed variation belongs in any such comparison.

**The trust range.** Engression's trust range can be computed from training data alone, which would give operators a "do not trust past here" limit before a record arrives. The registered test did not confirm it: the first run put the break at 4.25 °C, the closer 5.75 °C came from a later rerun, and every hour beyond 2.2 °C comes from one event. On present evidence it is not a usable limit. We did not compare it with other applicability limits, such as the area of applicability of Meyer & Pebesma (2021).

**Time is an input too.** With one-year training, the L2 net failed on ordinary days because of its linear time-trend input. Removing the trend fixed it; clipping it at its training maximum fixed only part. The trend lies past its training range with the longer windows too, and those did not fail, so we cannot say whether the cause is extrapolation in time or the overlap of trend and season within a single training year. Even with three years of training, removing the trend lowered both neural nets' real-record error (Section 5.4). Record heat often coincides with load growth, so studies of temperature extrapolation should check what their other inputs do at the edge of the training data.

**For forecasting practice.** Gradient-boosted trees with constant leaves should not be trusted past the training maximum without a smooth fallback, and smooth fallbacks should not carry an unbounded trend input.

**Gulf relevance.** Gulf grids routinely operate above 45 °C and keep setting records. Our one Gulf series, Sharjah 2020–21 (SEWA daily demand), holds a single day beyond its earlier record, too few to test, so the planned Sharjah case study was not reported (Section 7).

## 7. Deviations and limitations

Amendments 2–5 were written after the main results were seen; Amendment 5 also after the cold results with the load-shedding windows kept had been computed. Each was committed before the fits it governs, and Amendment 3's analysis A reuses existing fits.

**Deviations from the original protocol (PREREGISTRATION.md).**
- The label-free monitor comparisons (Q1, Q2) are not reported here; they are left to future work.
- Quantile LightGBM, conformal intervals and Chronos-2 were not run.
- The pre-registered five-member scikit-learn MLP was replaced by the PyTorch L2 net, so it shares engression's architecture.

**Deviations from Amendment 1.**
- The first registered run used 800 training steps; Amendment 1 fixes no step count (a working plan, not registered, said about 3,000). All reported results use 3,000 steps: 5 seeds for real records, one seed for pseudo-records rather than the three planned. The H2 breakpoint differs between the runs (4.25 °C against 5.75 °C; see 5.3), and the 800-step run did not meet H1 against the L2 net as written (excess −0.47 against −0.07, `PILOT2.md`); the 3,000-step runs meet it.
- The planned Sharjah case study and the conservation-appeal hours (Pre-registration, data section) were not reported: Sharjah holds a single day past its record.
- Demand lags are 48 h and 168 h, not 24 h, so the forecasts are truly day-ahead.
- Leave-one-event-out estimates were replaced by leave-one-operator-out within the dome. Outside the dome, no single event dominates.
- Pseudo-record intervals resample operator-days, not weather events as Amendment 1 specified.

**Deviations from Amendment 4.**
- The cooling-degree regression has its own trend column outside the feature list; the trend-free refit (T) removed it from that model as well.
- The test year is selected by UTC year and the test months by local month, as in the heat analysis, so a few local-time hours of 31 December of the year before the test year enter the cold test sets.
- The load-shedding windows were applied by the local date of each hour's end, so each ran from 23:00 on the day before its first day to 23:00 on its last day. For ERCO this excluded one record-cold hour before shedding began (23:00–24:00 on 14 February 2021) and kept the last hour of 18 February, when no load was shed.
- Weather events were formed from the record hours that remain after the load-shedding exclusion. The three-seed recomputation uses 2,000 bootstrap draws.
- The registered rule for seeds (S) was not met: its first condition is met exactly at the threshold and its second fails.
- Amendment 4's header gives 22:15 IST; its commit time is 22:02 IST, which is the reliable record.

**Deviations from Amendment 5.**
- ERCOT's file starts at hour-ending 01:00 on 15 February. Of the 96 hours in the window as implemented, 95 were replaced; the remaining hour (23:00–24:00 on 14 February, see above) is not in the file and stays excluded, as the amendment's rule for uncovered hours says.
- The hour alignment (hour-ending Central time, UTC = local + 6 h) follows the amendment; we could not verify it independently against measured load.

**Exploratory, not confirmatory.**
- Contrasting the coarse ranking with the fine ranking, and comparing raw error with control-adjusted error, were framed after seeing the pilots.
- The linear-leaf observation is exploratory.
- The in-range baseline, joint bootstrap, permutation tests, LightGBM-excluded analysis, fixed-order baseline and model-selection comparison in Section 5.5 were added after two independent reviews by separate Claude instances and are exploratory. The LightGBM-excluded and with-shed-window versions of the cold results, the comparison of ratio definitions and the averaging comparison of engression and the L2 net are exploratory, as are the ratio of ERCOT's estimate to EIA-930 demand plus reported load shed, the seed-noise ceiling in Section 5.5 and the minimum detectable difference.

**Limitations.**
- At heat, evidence beyond 2.2 °C past the record rests on a single weather event. At cold, 9 hours lie more than 2 °C past the record.
- Each operator-year ranks only five models, and several operator-years share weather events, so the transfer correlations rest on few independent units.
- Observed temperature flatters every model relative to operational practice.
- EIA-930 data faults were not corrected.
- The δ* estimate varies little across very different climates and was not validated on synthetic data.
- Pseudo-records are cut from the test year's own hours. An operator would have to run the test on earlier years, before a record happens; we did not test that version.
- The main three-year results keep the trend input, as registered; Section 5.4 reports them without it.
- Table 4 and the selection analysis use one pseudo-record seed, as registered, and the three-seed rerun weakens them. Cold pseudo-records use one seed. The joint bootstrap covers data resampling but not seed variation, and the intervals for pairing 2 hold the artificial score fixed.
- Measured demand during load shedding understates true demand. The primary cold analysis excludes two pre-specified windows, which removes all of Winter Storm Uri. The Uri sensitivity analysis uses ERCOT's estimate of load without load shed, which is itself a model output, so it measures agreement with that estimate. Operators with cold records and no load shedding would add independent events.

## 8. Reproducibility and AI use

The pre-registration, amendments, pilot reports, analysis scripts (`src/analysis/`), event list and result tables are at github.com/muzammil-labs/record-heat-monitors. Code not yet split into scripts (data panel, H2 fit, Section 5.5 extras and aggregation) is in the full analysis notebook, `src/analysis/analysis_notebook.ipynb`. **Use of AI.** I chose the question, set the goals and priorities, approved the design and each stage, decided what was made public and when, and I am responsible for the content. I used Claude (Anthropic) as an assistant for the literature search, the code, the analyses, the figures and the drafting. Details are in the README of the repository.

## References

- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. JASA 102, 359–378. doi:10.1198/016214506000001437
- Hong, T., & Fan, S. (2016). Probabilistic electric load forecasting: a tutorial review. Int. J. Forecasting 32, 914–938. doi:10.1016/j.ijforecast.2015.11.011
- Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. NeurIPS.
- Lawal, A., Pasbanigoloojeh, R., & Bilbis, A. L. (2026). Benchmarking uncertainty quantification for engineering regression under graded distribution shift. arXiv:2610.35356.
- Lu, N., Qin, D., Zhou, Y., Bai, L., Wen, Q., et al. (2026). Electricity load forecasting under extreme heat and cold waves. Nature Communications. doi:10.1038/s41467-026-77014-0
- Shen, X., & Meinshausen, N. (2024). Engression: extrapolation through the lens of distributional regression. Journal of the Royal Statistical Society Series B. doi:10.1093/jrsssb/qkae108
- Shi, Y., Li, J., & Li, Z. (2019). Gradient boosting with piece-wise linear regression trees. IJCAI. doi:10.24963/ijcai.2019/476
- Taori, R., Dave, A., Shankar, V., Carlini, N., Recht, B., & Schmidt, L. (2020). Measuring robustness to natural distribution shifts in image classification. NeurIPS. arXiv:2007.00644
- U.S. Energy Information Administration. Hourly Electric Grid Monitor (EIA-930). https://www.eia.gov/electricity/gridmonitor/ (accessed 12 Dec 2026).
- Vegur, N., & Bhasme, M. M. (2026). Synthetic corruptions understate class-wise conformal failures under real shift. arXiv:2612.05740.
- Zhang, Z., Fischer, E. M., Zscheischler, J., & Engelke, S. (2026). Physics-based models outperform AI weather forecasts of record-breaking extremes. Science Advances. doi:10.1126/sciadv.aec1433
- Baek, C., Jiang, Y., Raghunathan, A., & Kolter, J. Z. (2022). Agreement-on-the-line: predicting the performance of neural networks under distribution shift. NeurIPS. doi:10.52202/068431-1401
- Li, K., Rubungo, A. N., Lei, X., Persaud, D., Choudhary, K., et al. (2025). Probing out-of-distribution generalization in machine learning for materials. Communications Materials. doi:10.1038/s43246-024-00731-w
- Meyer, H., & Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. Methods in Ecology and Evolution. doi:10.1111/2041-210x.13650
- Miller, J., Taori, R., Raghunathan, A., Sagawa, S., Koh, P. W., et al. (2021). Accuracy on the line: on the strong correlation between out-of-distribution and in-distribution generalization. ICML, PMLR 139, 7721–7735.
- Chakraborty, T., Majumdar, N., VS, M., & Younes, G. (2026). Engression: modeling principles, recent advances, and applications to time series forecasting. arXiv:2612.01577.
