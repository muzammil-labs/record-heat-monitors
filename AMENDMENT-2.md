# Amendment 2: training-window robustness check (13 Dec 2026, 17:20 IST)

Written before any model is trained or any error is computed under the windows below. Only temperature counts per window have been looked at (`window_candidates`): a 1-year window gives 24 operator-years with record hours (476 hours, 108 of them more than 2 °C past the record), against 13 operator-years (175 hours, 68 of them more than 2 °C past) for the registered 3-year window.

## Why

With a 3-year window, every hour more than 2.2 °C past the record comes from one weather event, the 2021 heat dome. A shorter training history defines records against a shorter memory. That adds real heat waves beyond 2 °C past the record: Texas in July 2022, California in September 2022, the Pacific Northwest in August 2023, Las Vegas in 2024 and Duke in 2022.

## Design (otherwise identical to AMENDMENT-1)

- **Windows:** W = 1 and 2 years. Train on Y−W … Y−1 and test May–September of Y, for Y = 2021–2024 and all 12 operators. The record R is the maximum training temperature.
- **Models:** LightGBM, LightGBM with linear leaves, cooling-degree regression, L2 net and engression, all with the same features and settings as AMENDMENT-1. Neural nets use 3,000 steps and 5 seeds, averaged.
- **Trust range:** δ* is fitted per operator-year from training data only, with the same univariate pre-additive model. It is written to `results/delta_star_W{1,2}.csv` before any real-record error is computed.
- **Weather events:** record days are clustered by region and date. The regions are Pacific Northwest (BPAT, PGE, PACW, SCL), Desert Southwest (AZPS, SRP, NEVP, PNM), California (CISO), Texas (ERCO) and Southeast (DUK, FPL). Within a region, days at most 2 days apart form one event. Bootstrap intervals resample events.

## Questions and decision rules

- **R1 (coarse ranking).** Does the L2 net still have lower real-record error than LightGBM, and does LightGBM's record-to-in-range ratio stay above 1.5?
- **R2 (engression vs the L2 net).** Is the L2 net's raw error at least engression's on record hours more than 2 °C past the record, pooled over events, with the 95% interval reported? This is checked with and without the 2021 heat dome.
- **R3 (trust range).** We run the segmented fit of engression's error ratio against distance past the record, as in AMENDMENT-1. We count the result as consistent if the breakpoint lies within ±1 °C of the median δ* and its bootstrap interval excludes 0.

Every result is reported whichever way it falls. This check informs the robustness section of Paper 1; it does not replace the registered 3-year analysis.
