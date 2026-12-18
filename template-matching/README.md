# Template-matching versions under review

## Station workflow near the DAS fiber

Use [`stations_near_fiber/`](stations_near_fiber/README.md) for the recovered
three-month station driver, its matching helpers, the actual MAD15 detector and
6-second consolidation. The completed five-unique-station server CSV is
byte-identical to the current `TM_stations_92.csv`. A compact 2,111-hit table permits reproduction of its
92 selected events without downloading waveforms or recomputing correlations.

The active list has five distinct stations: KAUT, LON, MILD, PARA and RER.
Each station appears once. The completed three-month rerun removed the repeated
MILD entry and preserved every other scientific setting, including median +
15 MAD detection and 6-second consolidation. The seven confirmed original-only
events are not appended. Source spelling is MILD, not MILK. Earlier versions
remain in Git history. The older mixed-station notebook below is retained for historical
context and is not the designated near-fiber correlation driver.

## Server source recovered on 17 December 2026

`server_sources/` contains the same-directory server driver/helper snapshot,
with scientific code unchanged. It is separate from the historical/review
versions below. Its README documents the 2-10 Hz / 35-km / 18 x MAD settings,
the source/caption discrepancies, and the unverified legacy DAS time mapping.
The recovered drivers were not run during collection.

The existing `export_cc_timeseries.py` was used unchanged to produce
`../text-file/fig8_cc_stations.csv` from self-describing saved station CC results.
Legacy DAS array files use a different schema and have not been guessed into
the station dictionary format. See `../docs/server_recovery_report.md`.

This branch stages local files for author review. It does not certify that every
file is the production version used for the revised manuscript.

## Files

- `main_template_matching_algorithm.py`: unchanged historical driver (short August
  window, 3-second templates, 2-9.8 Hz). Retained until its replacement is approved.
- `main_template_matching_algorithm-julian_review.py`: local Downloads candidate
  with the August 23, 2023 21:00 to November 23, 2023 21:00 UTC matching window,
  5-second templates, channels `[0, 2500)`, 50 Hz input and a 2-10 Hz filter.
  Its template query covers August 25-31 and a 35-km radius. These settings are
  preserved, not changed to match manuscript wording. Server paths and matching
  helper-module versions still require verification. The multiprocessing code
  is not a portable, tested entry point and must not be imported to inspect it.
- `templates-seismometers_review.ipynb`: local Rainier_notebook working notebook,
  with original code preserved and outputs cleared. It mixes 11-station template
  preparation, four-West examples, and loading saved three-month result CSVs.
  This does not establish which stations produced the final catalog. Its last
  plot hardcodes 30 unmatched station detections, before regional screening.

## Before merging as final methods

1. Confirm the actual DAS production driver and helper versions from the server.
2. Reconcile the 2-10 Hz filter and 35-km template query with the manuscript.
3. The near-fiber station workflow has now completed the five-unique-station
   rerun; use `docs/station_tm_five_unique_run.json` for its current provenance.
4. Trace the final 85 DAS and 92 station detections to their saved source CSVs and
   the subsequent regional-screening/manual-review tables.
5. Run a small waveform example with the required data before a full rerun.

The original source collection did not run raw-data processing. A subsequent,
separately authorized station rerun completed with five unique stations; its
results now supply the canonical station CSV and saved-hit table.

## Recovered Figure 8 DAS table

`export_legacy_das_cc.py` reconstructs the driver's chronological minute-file
ordering and verifies every raw timestamp against the saved joined timestamp
vector. It uses the original 250-sample non-overlapping-window rule, including
discarding incomplete tails. It exports 30-minute extrema plus every CC sample
at or above 0.07 without recomputing correlations. The recovered table is
`../text-file/fig8_cc_DAS.csv`; details are in `../docs/das_cc_recovery.json`.
Both Figure 8 panels have now executed successfully from CSVs.
