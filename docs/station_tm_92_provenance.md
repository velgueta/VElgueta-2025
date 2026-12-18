# Provenance of the 92-event station template-matching catalog

**Historical audit:** this document describes the earlier repeated-MILD
catalog at commit `7857d41`. The canonical catalog has since been replaced by
the completed five-unique-station run. Use
[`station_tm_five_unique_run.json`](station_tm_five_unique_run.json) for current
provenance. Statements below about a paused run and an unchanged repository
catalog describe the audit at that earlier point, not the current workflow.

This investigation read existing files, source/checkpoint versions, relevant
execution-history entries and saved metadata. It did not download waveforms,
calculate new correlations or start a full/corrected run. The previously
prepared full job is paused. Original files and the paper catalog are unchanged.

## Catalog identity and processing chain

The repository's `text-file/catalogs/TM_stations_92.csv` is byte-identical to:

```text
/data/data4/veronica-scratch-rainier/swarm_august2023/results_cc_seis_test_noisefloor/CC_5sec-tem_2023-08-23_21.00-2023-11-23_21.00/detecciones_MAD_15/detecciones_global_dedup_6s.csv
```

Its SHA256 is
`74a0fee6b866653cd7167cc45a9b08be17e68914cfa64f26645af5738dd8a5e6`.
All **92 events** trace to the saved time/CC hits in their named source CSVs;
46 per-template files contribute retained events. These files belong to the
50-template MAD15 result set already archived as one compact hit table.

The saved chain is:

1. Three-month `cc_*.npy` network-correlation cache.
2. `run_detection_MAD15.py`: threshold `median(CC) + 15 * MAD(CC)`.
3. `merge_detections_6s_keepmax.py`: cluster consecutive gaps up to 6 s and
   retain the maximum-CC hit.
4. The final 92-event CSV above.

## Best-supported retained correlation driver

```text
/home/velgueta/notebooks/RainierDas/TM-seismometerdata/main_template_matching_algorithm_seis.py
```

Source SHA256:
`3f6ecdcf6c391ea8470cea55f39421584d77d549c212cc8710256ca03daaecb3`.
The driver selects this station order for both template and continuous-data
matrices, then calls `compute_correlations_seis`:

| Column | Station/channel |
| --- | --- |
| 1 | CC-KAUT-BHZ |
| 2 | UW-LON-HHZ |
| 3 | CC-MILD-BHZ |
| 4 | CC-PARA-BHZ |
| 5 | CC-MILD-BHZ |
| 6 | UW-RER-HHZ |

The helper calculates the network value as `np.nanmean(cc_by_sta, axis=1)`.
Thus, **five distinct physical stations contribute six columns, with MILD
included twice**. When both MILD columns are available and identical, they have
twice the weight of any other single station. Active counts are column counts.

This identification is supported by independent saved evidence:

| File | Last-modified time, UTC |
| --- | --- |
| Retained driver | 2026-02-14 08:14:09.715629 |
| First sampled cache file, `cc_000000.npy` | 2026-02-14 08:15:03.471598 |
| Last sampled cache file, `cc_132479.npy` | 2026-02-14 10:35:06.600838 |
| Full-run `summary_maxcc_20230823T210000_20231123T210000.csv` | 2026-02-14 10:36:04.593807 |

The 50-row full-run summary records **six active columns at 48 template maxima**
and three at two maxima. These counts do not imply six distinct stations.

The previously completed one-template, three-hour check also reproduced 2,136
interior CC windows from this cache using the retained six-column configuration:
maximum absolute difference `1.217004040876546e-7`. The five-unique-column
comparison differed by up to `0.03021936042912049`. That check was completed
before the present read-only investigation and was not repeated here. It
supports the sampled cache provenance, not a full three-month regeneration.

## Why the figures show five stations

IPython history session 5289, cell 9, reads the exact final CSV above. Cells
10 and 11 then select KAUT, LON, MILD, PARA and RER once each to download and
plot waveforms around those existing detections. They do not create the
three-month correlation cache or recalculate the detection catalog.

The original template HDF5 contains 11 station datasets. Having 11 stored
templates, averaging a selected matrix and displaying five waveform traces are
separate steps. The retained driver explicitly chooses the six columns above;
it does not average all 11 template datasets.

## Limits of the identification

No immutable launch-time driver snapshot or complete launch command was found
in the scoped source, backup, checkpoint, Git, Downloads and task-specific
execution-history search. No alternative three-month driver with five unique
entries was found linked to this final CSV. The retained file is therefore the
best-supported source based on converging code, timestamps, cache metadata and
the prior numerical check; exact historical script identity is not proven by a
recorded launch-time hash.

Machine-readable hashes, event-to-hit trace, timestamp samples and limited
history evidence are in `station_tm_92_provenance.json`. Individual history
cells are represented by hashes and their scientific role, not a full history
database. The earlier numerical metrics are in
`station_tm_upstream_validation.json`.
