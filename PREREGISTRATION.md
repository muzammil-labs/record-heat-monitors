# Pre-registration: harm monitors vs a range check on real record heat

Frozen before any model was trained or any monitor was run on the evaluation data. Data downloaded (step 1) but no forecast errors computed.

## Questions

- **Q1.** On real record-heat excursions, do published label-free harmful-shift monitors raise an alarm on *harmful* excursions earlier (in hours and in °C past the record) than a one-line range check?
- **Q2.** Do they raise fewer alarms on *harmless* excursions than the range check, i.e. do they separate harmful from harmless at all?
- Both directions of each answer will be reported. No hypothesis is favoured.

## Data

- **Demand:** EIA-930 hourly `Demand (MW)` and the operator's `Demand Forecast (MW)`, 2018-01-01 to 2024-12-31 (UTC), for BPAT, PGE, SCL, PACW, ERCO, CISO, AZPS, SRP, NEVP, PNM, DUK, FPL. Hours dropped: imputed-flagged demand, demand ≤ 0, and demand outside 0.3–3× the operator's 30-day rolling median.
- **Temperature:** hourly station observations (NOAA ISD via Meteostat bulk). Stations: Portland 72698 (BPAT, PGE), Seattle 72793 (SCL), Salem 72694 (PACW), Dallas 72259 + Houston 72243 + Austin 72254 (ERCO), Sacramento 72483 + Fresno 72389 (CISO), Phoenix 72278 (AZPS, SRP), Las Vegas 72386 (NEVP), Albuquerque 72365 (PNM), Charlotte 72314 (DUK), Miami 72202 (FPL). Operator temperature is the mean over its stations. Readings outside −40 to 55 °C or with an hour-to-hour jump above 10 °C are removed.

## Splits and events

- For each operator and test year Y in 2021–2024: train on 1 Jan (Y−3) to 31 Dec (Y−1); test on 1 May to 30 Sep of Y.
- **Record** R = the maximum hourly operator temperature in that training window.
- **Excursion hour:** a test hour with temperature > R.
- **Event:** a run of calendar days (local time) containing at least one excursion hour, with runs merged across gaps of ≤ 2 days. Event window = those days. **Depth** = max(temperature − R) over the event.

## Harm labels (scoring only, never seen by label-free monitors)

- For each event and model: **harmful** if the model's MAE over the event window ≥ 1.2 × its MAE over the same summer's in-range hours with temperature in [R − 5 °C, R]. If fewer than 48 such hours exist, all in-range summer hours are the comparator.
- Otherwise **harmless**. The 1.2 tolerance is fixed here; a sensitivity analysis at 1.1 and 1.5 will be reported as secondary.

## Models

1. Operator day-ahead forecast (EIA-930), the headline deployed model.
2. LightGBM point (L2) and quantile (5% and 95%) models. Features: temperature, relative humidity, hour, day of week, month, US federal holiday flag, temperature lags 1–3 h, running daily max temperature, demand lags 24 h and 168 h.
3. A 5-member MLP ensemble (scikit-learn, standardized features, seeds 0–4).
4. Split-conformal 90% intervals on LightGBM residuals, calibrated on the last 20% of the training window.
5. Chronos-2 zero-shot, day-ahead, 512-hour context, temperature as a known future covariate, run on event windows and on matched in-range comparison windows.

Random models use 3 seeds (0, 1, 2), except the 5-seed ensemble.

## Monitors (α = 0.05 where a level applies)

Each monitor streams the test season hour by hour from 1 May.

- **Range check:** alarm when temperature > R. No statistics.
- **KS test:** 168-hour sliding window of temperature vs the training reference; alarm at p < 0.001.
- **Classifier two-sample test:** same window; LightGBM classifier, alarm if held-out AUC > 0.70.
- **Amoukou et al. (NeurIPS 2024), quantile detector, second test (their Eq. 24, the one their experiments use):**
  - The last 20% of the training window is the calibration set, split in half.
  - Error estimator: a LightGBM regressor of absolute error, trained on the first half. The paper uses a random-forest regressor; LightGBM is a stand-in, and an RF run is reported as a check.
  - On the second half, grid-search p ∈ {0.50, 0.55, …, 0.95} for the true-error quantile q and p̂ ∈ {0.1, …, 0.9} for the estimated-error quantile q̂. Keep the pair that maximises selector power subject to FDP < 0.2.
  - Lower bound: predictably-mixed empirical-Bernstein confidence sequence on the production proportion selected.
  - Upper bound: Hoeffding interval, w_n = sqrt(log(2/α)/(2n)), on the source proportion selected with E > q.
  - α_source = α_prod = 0.025, split equally inside α_prod.
  - ε_tol = 0, as in the paper's experiments. 0.05 is reported as secondary.
  - Reimplemented from the paper's equations. Validated first on a synthetic regression shift in the style of their feature-ablation setup, where the harmful/harmless truth is known.
- **Mougan et al. (TMLR 2025) explanation shift:** official `skshift` ExplanationShiftDetector on a 168-hour window vs the training reference; alarm if AUC > 0.70. Only for models that expose SHAP values (LightGBM).
- **Oracle, Podkopaev & Ramdas (ICLR 2022):** the same quantile-exceedance risk computed from true errors with the same confidence sequence. An upper reference, not a label-free method.

## Metrics

- **Detection:** an alarm within [event start, event end + 48 h].
- **Primary:** detection rate on harmful events; alarm rate on harmless events; detection delay in hours and in °C past R at the alarm.
- **Secondary:** alarms per 1,000 in-range test hours (base false-alarm rate); sensitivity to the harm tolerance; a robustness run with forecast instead of observed temperature, if archived forecasts are available.
- **Uncertainty:** event-level bootstrap, 2,000 resamples, 95% percentile intervals; events are the resampling unit.

## Separate reporting

- Conservation-appeal hours: CAISO Flex Alerts, Sep 2022; ERCOT conservation appeals, summer 2023.
- Sharjah (UAE, SEWA 2020–2021, daily): a case study, not pooled.

## Deviations

Any change after this file is committed is listed in the paper with its reason.
