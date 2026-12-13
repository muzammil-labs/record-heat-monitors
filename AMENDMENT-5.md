# Amendment 5: Winter Storm Uri with ERCOT's estimated load without load shed (14 Dec 2026; the commit time is the record)

Written and committed before the ERCOT file below is opened and before any error is computed on the hours it affects. It adds one sensitivity analysis to Section 5.6 of Paper 1. The primary cold analysis of Amendment 4 (load-shedding windows excluded) is unchanged and stays primary.

## Data

ERCOT, "Available Generation and Estimated Load without Load Shed Data" (xlsx, posted on ercot.com/about/legal/february2021, March 2021). ERCOT's estimate of what load would have been without rotating outages is itself a model output, not a measurement. Errors computed against it measure agreement with ERCOT's estimate.

## Rule for replacing demand

1. Only ERCO hours inside the pre-specified exclusion window of Amendment 4 (15–18 February 2021, local time) are affected. The DUK window (24 December 2022) stays excluded; there is no comparable estimate for it.
2. For each hour in the window that the file covers, EIA-930 demand is replaced by ERCOT's estimated load without load shed. If the file is sub-hourly, its values are averaged over the hour, matched to the EIA-930 hour-ending convention in local (Central) time. Hours in the window that the file does not cover stay excluded.
3. Scale check: if the file also gives ERCOT's actual (served) load for hours before load shedding began (before 01:00 on 15 February), the median ratio of EIA-930 ERCO demand to that actual load over those hours scales the estimate. If no such hours exist, the estimate is used as it is. The ratio is reported.
4. Nothing else changes: no model is refitted (ERCO 2021 training years are 2018–2020), and the stored predictions of Amendment 4 are reused for full-data and pseudo-cold-record models. The operator's day-ahead forecast is scored against the same replaced demand.

## Analysis and reporting

C1, C2 and C3 are recomputed exactly as in Amendment 4 (weather events, bootstrap, in-range cold baseline, per-hour ratio, operator-years with at least 5 cold-record hours), with ERCO 2021 included. Results are reported as a sensitivity analysis next to the primary results, whichever way they fall, with the number of hours replaced and the scale ratio. No new decision rule is registered; the Amendment 4 rules are reported for this sample as descriptive.
