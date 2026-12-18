# Seismometer template matching near the DAS fiber

Recovered from `/home/velgueta/notebooks/RainierDas/TM-seismometerdata/` and
the saved three-month station-correlation result directory. This is distinct
from the older mixed-station notebook retained elsewhere in the repository.
Original server files were read only. No waveforms or correlation arrays were
copied, and no template-matching run was repeated.

## Source files

| Repository file | Original server filename | Role |
| --- | --- | --- |
| `run_template_matching.py` | `main_template_matching_algorithm_seis.py` | Download continuous station blocks and correlate the saved templates. |
| `station_analysis.py` | `getanalisisfiles_seis.py` | Network correlation, lag selection and active-column mask; also retains the original older helper functions. |
| `station_correlation.py` | `templatematching_seis.py` | Normalized correlation in consecutive template-length windows. |
| `detect_MAD15.py` | `run_detection_MAD15.py`, beside the saved results | Extract hits at `median(CC) + 15 * MAD(CC)`. |
| `merge_detections_6s.py` | `detecciones_MAD_15/merge_detections_6s_keepmax.py` | Join hits across templates, cluster consecutive gaps of at most 6 s, and retain the highest CC per cluster. |
| `reproduce_catalog.py` | Repository utility | Restore the saved per-template hit tables temporarily and run the recovered merge script. |

Module filenames/imports and diagnostics are in English. Comments were removed
and trailing whitespace in multiline strings normalized. Required output paths
were made explicit so the recovered processing driver and detector do not write
into the original server directories. Scientific settings were preserved.
Exact source paths, hashes and transformations are in
`../../docs/station_template_matching_recovery.json`.

## Actual station configuration

The active source list, in order, is:

```python
["CC-KAUT-BHZ", "UW-LON-HHZ", "CC-MILD-BHZ",
 "CC-PARA-BHZ", "CC-MILD-BHZ", "UW-RER-HHZ"]
```

**There are five distinct stations and six columns: MILD is repeated.** The
source spells this station `MILD`, not `MILK`. The mean correlation and active
count operate on columns, so MILD can contribute twice; `min_active=3` counts
columns, not necessarily three distinct stations. This configuration has been
preserved for reproducibility. Removing the repetition or substituting a station
would be a scientific processing change requiring a separate comparison.

Other source settings are 50 Hz, a 2–10 Hz four-corner zero-phase filter,
5-second templates, a correlation-lag search of ±2 s, daily input blocks and
23 August 2023 21:00 through 23 November 2023 21:00 UTC. The network calculation
requires at least three active columns. Older, unused helper routines contain
other thresholds; the recovered detection entry point uses median + 15 MAD.
The template HDF5 files and external waveform service remain prerequisites for
a full rerun. This directory does not yet supply the template-creation workflow.

## Reproduce the saved 92-event catalog

The 50 saved per-template detection CSVs contain **2,154 hits**. They are stored
in one compact table, `text-file/template_matching/station_TM_MAD15_hits.csv`,
with their time and CC text unchanged and the source filename retained. The
original final server CSV is byte-identical to the existing
`text-file/catalogs/TM_stations_92.csv`.

From the repository root:

```bash
python template-matching/stations_near_fiber/reproduce_catalog.py
```

This uses pandas and the recovered 6-second consolidation code. It writes
`figures/station_TM_MAD15_reproduced.csv`; no waveform downloads, correlations,
clock corrections or new event classifications are performed. Empty source
tables contribute no rows and need not be restored by this utility.
Figure S5 consumes the existing 92-event catalog. Figure 8 uses the compact CC
table in `text-file/fig8_cc_stations.csv`, exported from the same correlation
cache; its display threshold of 0.55 is separate from the MAD15 detection rule.

## Full processing, external data required

The original cache is under
`/data/data4/veronica-scratch-rainier/swarm_august2023/results_cc_seis_test_noisefloor/CC_5sec-tem_2023-08-23_21.00-2023-11-23_21.00`.
The correlation driver keeps the original external template input directory,
but requires `RAINIER_STATION_TM_CC_OUTPUT` to name a separate output directory.
It downloads and processes the full interval when executed. Do not import it
for inspection: it initializes the waveform client at module scope.

The detector reads cached `cc_*.npy` files below its current working directory
and requires `RAINIER_STATION_TM_DETECTIONS_OUTPUT` for separate output. The
merge script reads `*_detections_MAD15.csv` from its current working directory
and writes `station_TM_MAD15_deduplicated_6s.csv` there. Use a separate working
directory for consolidation, as the compact reproduction utility does.
The driver/detector were syntax- and source-checked; full downloads and
correlations were not rerun. Runtime for a full run was not measured here.

## Upstream validation scope

A follow-up used the original loading, filtering and correlation functions with
one original template (`20230827T101023`) and the saved three-hour test interval
(27 August 2023, 08:00-11:00 UTC). Across 2,136 interior windows, the six-column
version matches both the saved short-run cache and the corresponding three-month
cache segment within 1e-6; the maximum difference is approximately 1.22e-7.
The five-unique-station version differs by up to approximately 0.03022. Exact
metrics and scope are in `../../docs/station_tm_upstream_validation.json`.

The saved full-run summary records six active columns for 48 template maxima
and three for two maxima. The five-entry lists found in IPython history belong
to waveform inspection/plotting of existing detections, not a recovered
three-month correlation driver. No alternative five-entry production driver
was identified in the scoped source/checkpoint/history search.

Reproducing 92 events from saved detection tables verifies consolidation. The
short upstream comparison additionally checks the correlation source on one
segment. Neither check is a full regeneration of the 92-event catalog from all
three months of waveforms. A complete run using copies of the original scripts
and a separate output directory is prepared but has not been launched.

## Provenance of the 92-event catalog

The [read-only provenance audit](../../docs/station_tm_92_provenance.md) traces
all 92 events to the original MAD15 hit files and records the code/cache
chronology, exact source hash and station-average evidence. The retained driver
is the best-supported source for this cache; no immutable launch-time script
snapshot or full launch command was found. The evidence supports five distinct
stations with MILD contributing twice, rather than an unqualified claim of five
equally weighted stations. No new full or corrected run was launched; the
prepared job is paused under the author's current instruction.
