# Amendment 4: cold records, trend-free main models, more pseudo-record seeds (13 Dec 2026, 22:15 IST)

Written before any model is fitted for the analyses below. Only temperatures have been looked at for cold records (`.cache/cold_candidates.csv`): with a three-year window, 14 operator-years have hours colder than the training minimum in January, February or December (222 hours; 39 of them more than 2 °C past the record). Those 39 hours come from several weather events: Winter Storm Uri (ERCO, February 2021), Winter Storm Elliott (DUK, December 2022), the Pacific Northwest cold of December 2022 and January 2024, and Seattle in December 2021. All results are reported whichever way they fall. None replaces a registered analysis; each adds a section or a robustness paragraph to Paper 1.

## C. Cold records

**Design.** Mirror of the heat analysis. For test year Y = 2021–2024 and all 12 operators: train on all hours of Y−3 … Y−1 with the same features, models and settings as the main analysis (trend input kept; neural nets 3,000 steps, 5 seeds for full-data models). The cold record Rmin is the minimum training temperature. A cold-record hour is a January, February or December hour of Y colder than Rmin. In-range cold hours are hours of the same months with Rmin ≤ temperature < Rmin + 5 °C.

**Pseudo-cold-records.** For k = 1 … 5: cut-off c = Rmin + k. Remove every training day whose daily minimum temperature is below c and retrain; test on hours of the test months with Rmin ≤ temperature < c. Control: the same model trained on a random subset of the training years of the same size. Neural nets use one seed for pseudo-cold-records, as in the main analysis.

**Load shedding.** Measured demand is served load, so it understates true demand during rotating outages. We pre-specify two exclusion windows: ERCO 15–18 February 2021 (all hours) and DUK 24 December 2022 (all hours). Every cold result is reported with and without these windows; the version without them is primary.

**Events.** Cold-record days are clustered by region (Pacific Northwest: BPAT, PGE, PACW, SCL; Desert Southwest: AZPS, SRP, NEVP, PNM; California: CISO; Texas: ERCO; Southeast: DUK, FPL), with days at most 2 days apart forming one event. Intervals resample events.

**Questions.**
- **C1 (coarse ranking).** Is the L2 net's real-cold-record error lower than LightGBM's, and is LightGBM's ratio of cold-record error to in-range cold error above 1.5?
- **C2 (transfer).** For operator-years with at least 5 cold-record hours, the mean within-operator-year Spearman correlation between pseudo-cold-record raw error (hours at least 2 °C past the cut-off) and real-cold-record raw error, computed as in Amendment 3 analysis A, with the in-range cold baseline of Section 5.5. C2 is supported if the mean within-operator-year rho is at least 0.5 and exceeds the in-range baseline's.
- **C3 (metric).** Is the agreement for pairing 2 (excess over control vs ratio to in-range error) lower than for pairing 1 (raw vs raw)?
- No trust-range test is made for cold records: the δ* estimate assumes an increasing response to temperature.

## T. Main models without the trend input

Refit all five models for the 13 three-year operator-years with the linear trend input removed (otherwise unchanged; neural nets 5 seeds). Report Table 2 for these fits (real-record and in-range error). The main conclusions are counted as robust to the trend input if the L2 net's real-record error stays below LightGBM's and LightGBM's ratio to in-range error stays above 1.5. Whether engression or the L2 net is ahead is reported without a rule.

## S. Three pseudo-record seeds

Amendment 1 planned three seeds for pseudo-records; the main analysis used one. Add seeds 1 and 2 for the L2 net and engression (cut-off and control models) for cut-offs k = 2 … 5, which are the only cut-offs that produce hours at least 2 °C past the cut-off. Recompute the H1 excess table, Amendment 3 analysis A and the Section 5.5 baseline with the three-seed average. The transfer result is counted as robust to seeds if the mean within-operator-year rho (pairing 1) stays at or above 0.6 and its difference from the in-range baseline still excludes 0 under the joint bootstrap.

## Order of work

C first, then T, then S. Each result is written to its own file before the next starts.
