# Pilot 2: engression extrapolation test (13 Dec 2026)

Follows AMENDMENT-1.md (commit 7bf56e5, public before any engression fit). PREREGISTRATION.md and AMENDMENT-1.md are unchanged.

## Verdict against the "this is an 8" rule

1. **H1 against LightGBM: met.** At 2–5 °C past the cut-off, engression's excess error is −0.47 points [−0.62, −0.32] against +7.53 [7.27, 7.75] for LightGBM (difference −8.00 [−8.31, −7.71]).
2. **H1 against the L2 neural net: not met as written.** The same-architecture L2 net also extrapolates almost perfectly (excess −0.07 [−0.31, 0.15]). Engression is better by 0.40 points [−0.62, −0.20], real but tiny, and a "30% lower" rule is degenerate when both numbers sit near zero.
3. **Kill rule: not triggered.** Engression beats the cooling-degree regression by 3.38 points [−3.62, −3.10].
4. **H2 (trust boundary): not confirmed.** The fitted breakpoint in engression's error is 4.25 °C past the training maximum (bootstrap range 0–5.25 °C), against a predicted median δ* of 5.97 °C ± 1. Everything beyond 2.2 °C rests on one weather event, the 2021 heat dome (85 of the 175 real-record hours).
5. **H3 (natural vs artificial): the gain shrinks.** Engression's advantage over LightGBM is 6.5 points at 3–6 °C on real records vs 11.8 on pseudo-records (one event). Against the L2 net it reverses beyond 1 °C (−0.6 to −2.6 points). In the heat dome engression's error is 2.19× its in-range baseline; the L2 net's is 1.33× and LightGBM with linear trees 1.08×.

**Overall: not an 8.** The honest summary is "neural nets extrapolate, trees don't; engression's specific boundary is not confirmed at real records, and engression is not better than a plain net there". About 6/10. Do not lock engression as Paper 1 on this evidence.

## What was run

- 13 operator-years with real-record hours (AZPS 2023, BPAT 2021, CISO 2022, DUK 2022, ERCO 2022 and 2023, NEVP 2021 and 2024, PACW 2021, PGE 2021, PNM 2021, SCL 2021, SRP 2023); test May–Sep, trained on the previous three years; features as in Pilot A.
- δ* (`results/delta_star.csv`) was fitted and written before any model fit or real-record error: median 5.97 °C, range 4.74–6.89, seed spread under 0.1 °C. Seed 0 is the official value.
- Models: LightGBM; LightGBM linear trees; cooling-degree regression (hinge in temperature, grid-searched balance point, calendar terms, two demand lags); L2 neural net; engression (official package 1.1.0). Neural nets use 3 seeds, errors averaged across seeds.
- Pseudo-records: cut-offs 1–5 °C below the training maximum; excess error = error minus a size-matched random-subset control (one seed for the neural controls).
- Real records: 175 hours across 14 weather events; excess = error minus the same model's mean error on hot in-range hours (within 5 °C below the maximum) of that operator-year. Intervals are bootstrapped over weather events (real) and calendar dates (pseudo).

## Deviations and caveats

- 800 training steps for the neural nets (the plan said about 3,000) to fit the time; the neural nets may be under-trained.
- Neural control fits use one seed; demand lags are 48 h and 168 h (day-ahead), not 24 h.
- The L2 net is my own implementation of the same three-layer architecture (not the package).
- Kill-rule check and real-record analysis were run on the same stored predictions; real-record errors were not looked at until the kill rule had been checked.
- δ* is suspiciously uniform (4.7–6.9 °C) across very different climates. It may reflect the flexible noise parameterisation, not physics; it was not validated on synthetic data.
- Only one event (the heat dome) lies beyond 2.2 °C, so H2 is barely testable with these records.
- A single run, no sensitivity analysis on the architecture.

## Files

`results/delta_star.csv`, `results/engression_pilot.csv` (real-record error by bin and model), `results/engression_pilot_figure.png`.
