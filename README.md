# Record-heat extrapolation benchmark for electricity demand forecasts

Do tests that hold out the hottest part of the training data predict how a demand forecast behaves at a **real** record heat wave? This repository holds a pre-registered study on hourly data from 12 US grid operators (EIA-930, 2018–2024).

**Paper:** `paper/draft.md` (preprint; DOI to be added)
**Author:** [Author name], Lords Institute of Engineering and Technology, Hyderabad

## Main findings (3-year training window)

| | Real record hours (175 h, 14 heat waves) | 2021 heat dome (85 h, up to 8.9 °C past the record) |
|---|---|---|
| LightGBM | 10.6% error (4.5% on normal hot hours) | 13.0% |
| Plain neural net (L2 loss) | 3.9% (3.9%) | 4.4% |
| Engression | 4.5% (4.0%) | 5.4% |

- **The artificial test predicts real-record rankings.** Ranked by raw error, pseudo-record results order the five models like real records do (mean within-operator Spearman 0.71 [0.52, 0.78]), better than ordinary in-range accuracy does (0.42). That advantage comes from flagging tree ensembles, which fail past the training range; among the other four models the test ranks no better than in-range accuracy (0.49 against 0.45).
- **The metric changes the finer ranking.** Error relative to a size-matched control transfers worse (0.40), favours engression, and doubles the cost of choosing a model by it.
- **Two expectations not confirmed.** Engression's theory-derived trust range was not confirmed at real records. With one-year training the neural net failed even on ordinary hot hours because its time-trend input was outside the training range; removing it fixed the failure.

## Pre-registration trail

| File | What it fixed | When |
|---|---|---|
| `PREREGISTRATION.md` | Original protocol (data, events, models, monitors) | commit 4424c1c, 13 Dec 2026 02:40 IST, before any model was trained |
| `AMENDMENT-1.md` | Engression trust-range test (H1–H3, kill rule) | commit 7bf56e5, before any engression fit |
| `AMENDMENT-2.md` | 1- and 2-year training-window robustness check | commit 37b8bf0, before any fit under those windows (first pushed 13 Dec 2026, evening) |
| `AMENDMENT-4.md` | Cold records, trend-free main models, three pseudo-record seeds | commit d990d31, pushed before any fit |
| `AMENDMENT-3.md` | Transfer correlation and time-trend diagnosis | commit 5d5e636, before any new fit (first pushed 13 Dec 2026, evening) |
| `PILOT2.md` | Exploratory pilot report and its deviations | after the pilot |

Deviations from these documents are listed in Section 7 of the paper.

## Contents

- `src/analysis/`: data building, model fitting and window/diagnostic drivers (`pilot2_lib.py` holds the models and the trust-range fit).
- `src/monitors.py`: label-free harmful-shift monitors (Amoukou et al. 2024 reimplementation, range check, KS test).
- `results/`:
  - `events.csv`: the 20 record-heat excursions.
  - `delta_star*.csv`: trust ranges, computed before any test error (committed together with the results).
  - `paper1_numbers*.csv`: every number quoted in the paper.
  - `robust_seed_spread.csv`: per-seed errors.
  - `paper1_figure1.png`: Figure 1.
- `paper/`: the draft (`draft.md`) and its LaTeX build (`latex/paper.pdf`).

## Data

- **Demand:** U.S. Energy Information Administration, Hourly Electric Grid Monitor (EIA-930), six-month balance files 2018–2024.
- **Temperature:** NOAA station observations via Meteostat bulk files.

Both are public and free. The panel is rebuilt from these sources; no raw data is redistributed here.

## AI use

The author used Claude (Anthropic) for literature search, code and drafting. The author designed the study, checked every number against the result files, and is responsible for the content.

## Licence

Code: MIT. Text and figures: CC BY 4.0.
