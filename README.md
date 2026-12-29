# Record-heat extrapolation benchmark for electricity demand forecasts

Do tests that hold out the hottest part of the training data predict how a demand forecast behaves at a **real** record heat wave? This repository holds a pre-registered study on hourly data from 12 US grid operators (EIA-930, 2018–2024).

**Paper:** [`paper/latex/paper.pdf`](paper/latex/paper.pdf) (source `paper/draft.md`; preprint, not peer reviewed). DOI (all versions): [10.5281/zenodo.25188115](https://doi.org/10.5281/zenodo.25188115). The text here is version 3.11, which corrects the statement on AI use and one sentence of the discussion; no result changed. Cite via `CITATION.cff`.
**Author:** Mohammed Muzammil, Lords Institute of Engineering and Technology, Hyderabad (mohdmuzammil.dev@gmail.com) · ORCID [0009-0003-6272-1575](https://orcid.org/0009-0003-6272-1575)

![Forecast error of five models on artificial pseudo-records (left) and on real record heat (right)](results/paper1_figure1.png)

*Left: error when the hottest training days are held out. Right: error at real record heat, by how far past the training maximum it went.*

## Main findings (3-year training window)

| | Real record hours (175 h, 14 heat waves) | 2021 heat dome (85 h, up to 8.9 °C past the record) |
|---|---|---|
| LightGBM | 10.6% error (4.5% on normal hot hours) | 13.0% |
| Plain neural net (L2 loss) | 3.9% (3.9%) | 4.4% |
| Engression | 4.5% (4.0%) | 5.4% |

- **The artificial test flags the model that fails, and little more.** Holding out the hottest training days correctly flags LightGBM (constant leaves), which fails at real record heat and cold. Beyond that, with three pseudo-record seeds its ranking agrees with real records at 0.60 against 0.42 for ordinary in-range accuracy, and the joint interval for the difference [−0.05, 0.31] includes zero. Among the four smooth models it is no better than in-range accuracy (0.29 against 0.45).
- **The metric matters.** Error relative to a size-matched control transfers worse than raw error, at heat and at cold.
- **Cold records (Amendment 4)** show the same coarse ranking; a Winter Storm Uri sensitivity check with ERCOT's estimated load without load shed (Amendment 5) changes little.
- **Not confirmed.** Engression's theory-derived trust range was not confirmed at real records. With one-year training the neural net failed even on ordinary hot hours because of its time-trend input; removing it fixed the failure.

Full details and every number: `paper/draft.md` (current version) and `results/`.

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

**Running the code.** The scripts in `src/analysis/` read and write a work folder set by the environment variable `RHM_WORKDIR` (default: `work/` in the repository). Its `.cache/` subfolder holds the data panel, which `src/analysis/analysis_notebook.ipynb` builds from the public sources below. The notebook is the original working log, so its cells keep the folder paths of the machine it was run on.

## Data

- **Demand:** U.S. Energy Information Administration, Hourly Electric Grid Monitor (EIA-930), six-month balance files 2018–2024.
- **Temperature:** NOAA station observations via Meteostat bulk files.

Both are public and free. The panel is rebuilt from these sources; no raw data is redistributed here.

## AI use

I chose the question, set the goals and priorities, approved the design and each stage, decided what was made public and when, and I am responsible for the content. I used Claude (Anthropic) as an assistant for the literature search, the code, the analyses, the figures and the drafting. Two reviews of the analysis, after which the exploratory checks of Section 5.5 were added, were done by separate Claude instances.

## Licence

Code: MIT (`LICENSE`). Text, figures and result tables: CC BY 4.0 (`LICENSE-CC-BY-4.0.md`).

## How to cite

Muzammil, M. (2026). *Do artificial extrapolation tests predict performance at record heat and cold? A pre-registered check on 12 US grid operators.* Preprint, Zenodo. https://doi.org/10.5281/zenodo.25188115

GitHub's "Cite this repository" button gives the same entry in APA and BibTeX.
