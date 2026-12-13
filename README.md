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

- **Coarse ranking holds.** Artificial "pseudo-record" tests correctly predict that tree ensembles fail past the training range while neural nets hold.
- **The metric changes the finer ranking.** Error relative to a size-matched control favours engression on pseudo-records. Raw error does not, and real records widen the gap.
- **One suggestive match.** Engression's theoretical trust range, fixed from training data before testing (5.97 °C), sits near where its error actually turned upward (5.75 °C). Beyond 2.2 °C this rests on a single heat wave.

## Pre-registration trail

| File | What it fixed | When |
|---|---|---|
| `PREREGISTRATION.md` | Original protocol (data, events, models, monitors) | commit 4424c1c, 13 Dec 2026 02:40 IST, before any model was trained |
| `AMENDMENT-1.md` | Engression trust-range test (H1–H3, kill rule) | commit 7bf56e5, before any engression fit |
| `AMENDMENT-2.md` | 1- and 2-year training-window robustness check | commit 37b8bf0, before any fit under those windows |
| `PILOT2.md` | Exploratory pilot report and its deviations | after the pilot |

Deviations from these documents are listed in Section 7 of the paper.

## Contents

- `src/monitors.py`: label-free harmful-shift monitors (Amoukou et al. 2024 reimplementation, range check, KS test).
- `results/`:
  - `events.csv`: the 20 record-heat excursions.
  - `delta_star*.csv`: trust ranges, written before any test error was computed.
  - `paper1_numbers*.csv`: every number quoted in the paper.
  - `robust_seed_spread.csv`: per-seed errors.
  - `paper1_figure1.png`: Figure 1.
- `paper/`: the draft.

## Data

- **Demand:** U.S. Energy Information Administration, Hourly Electric Grid Monitor (EIA-930), six-month balance files 2018–2024.
- **Temperature:** NOAA station observations via Meteostat bulk files.

Both are public and free. The panel is rebuilt from these sources; no raw data is redistributed here.

## AI use

The author used Claude (Anthropic) for literature search, code and drafting. The author designed the study, checked every number against the result files, and is responsible for the content.

## Licence

Code: MIT. Text and figures: CC BY 4.0.
