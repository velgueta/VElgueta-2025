# Seismometer template matching near the DAS fiber

The selected result is **92 automatic detections from five unique stations**:
KAUT, LON, MILD, PARA and RER. Each station contributes once to the
available-station correlation mean. The station code is MILD, not MILK.

The full three-month run completed on 18 December 2026 in a new server output
directory. Original source folders and results were read only. The earlier
implementation counted MILD twice; its code and tables remain in Git history
at commit `7857d41`. The seven confirmed original-only earthquakes are **not**
appended to the current 92 automatic detections.

## Selected CSV and reproduction without waveforms

Use [`text-file/catalogs/TM_stations_92.csv`](../../text-file/catalogs/TM_stations_92.csv).
It is byte-identical to the completed five-unique-station server catalog.
`event_time_utc` and `time` are saved **detection times**, not earthquake origin
times; `cc` is the winning network correlation, `template_id` identifies its
template, and `source_csv` identifies its per-template hit table.

The compact [`station_TM_MAD15_hits.csv`](../../text-file/template_matching/station_TM_MAD15_hits.csv)
contains all **2,111 above-threshold hits from 50 templates** in this run.
Original time/CC text is preserved. Reconstruct the selected detections with:

```bash
python template-matching/stations_near_fiber/reproduce_catalog.py
```

This runs the recovered consolidation code in a temporary directory and writes
`figures/station_TM_MAD15_reproduced.csv`. No waveforms or correlations are read.
Tiny CC serialization differences can occur with pandas versions; detection
times, winning templates and source selections must agree. Source hashes and
validation are in [`docs/station_tm_five_unique_run.json`](../../docs/station_tm_five_unique_run.json).

## Code and scientific settings

| File | Role |
| --- | --- |
| `run_template_matching.py` | Load continuous blocks and correlate templates, using five unique station columns. |
| `station_analysis.py` | Network correlation, lag selection and active-column mask. |
| `station_correlation.py` | Normalized correlation in template-length windows. |
| `detect_MAD15.py` | Select hits at `median(CC) + 15 * MAD(CC)` per template over finite saved correlations. |
| `merge_detections_6s.py` | Chain consecutive hit gaps of at most 6 s and keep the highest CC per cluster. |
| `reproduce_catalog.py` | Reconstruct the catalog from the compact saved-hit table. |

The active station list is:

```python
["CC-KAUT-BHZ", "UW-LON-HHZ", "CC-MILD-BHZ",
 "CC-PARA-BHZ", "UW-RER-HHZ"]
```

The run preserved 50-Hz sampling, the 2-10 Hz four-corner zero-phase filter,
5-second templates, a +/-2-second lag search, daily blocks, at least three
active columns, and **23 August 2023 21:00 to 23 November 2023 21:00 UTC**.
Removing the repeated MILD entry was the only scientific configuration change.
The multiplier remains **15 MAD**; absolute CC thresholds are recalculated
from the five-station correlations, not manually retuned.

## Full processing with external inputs

External template HDF5 files and the waveform service remain prerequisites.
Template creation and raw data are not supplied here. Do not import the driver
for inspection: it initializes a waveform client at module scope.

1. Set `RAINIER_STATION_TM_CC_OUTPUT` to a fresh output root and run
   `run_template_matching.py` with the external templates available.
2. From the generated correlation-cache directory, run `detect_MAD15.py`,
   setting `RAINIER_STATION_TM_DETECTIONS_OUTPUT` to a separate directory.
3. From that detection directory, run `merge_detections_6s.py`. It writes
   `station_TM_MAD15_deduplicated_6s.csv`.

The completed cache remains at
`/home/velgueta/rainier_station_tm_five_unique_validation/CC_5sec-tem_2023-08-23_21.00-2023-11-23_21.00`.
The full run completed 92 daily blocks and 50 templates in about 1 h 44 min,
including detection and consolidation. Runtime depends on resources and the
waveform service.

Existing daily gap handling was unchanged: the loader uses the first returned
trace and pads short arrays. This is a shared processing limitation.

## Figure scope and historical audits

Figure S5 reads the canonical station catalog above. This update does not
regenerate manuscript figures or change their matching tolerances, dates,
filters or exclusions. `text-file/fig8_cc_stations.csv` still comes from the
**earlier repeated-MILD cache**, not the new run; it must not be described as an
export of the five-unique-station correlations. Its display threshold of 0.55
is separate from the MAD15 detection rule.

The earlier audit in `docs/station_tm_92_provenance.md` and the short test in
`docs/station_tm_upstream_validation.json` describe the superseded weighting.
The current completed-run report is `docs/station_tm_five_unique_run.json`.
No original server files were changed and no raw waveform, HDF5 or correlation
arrays are included in this update.
