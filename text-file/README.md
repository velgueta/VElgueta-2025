# Data tables

Small tables used to draw the figures. Times are UTC; the time basis depends on
the catalog. Raw waveforms are available separately in the
[Rainier DAS archive](https://dasway.ess.washington.edu/mora/index.html).

## Find a dataset

| Data | Location |
| --- | --- |
| Event catalogs and current selections | [Catalog guide](catalogs/README.md) |
| Final five-station TM result | [92-detection CSV](catalogs/TM_stations_92.csv) |
| Catalog row counts, time columns and hashes | [Catalog inventory](catalogs/catalog_inventory.csv) |
| Saved station-TM hits | [2,111-hit table](template_matching/station_TM_MAD15_hits.csv) |
| Waveform verification results | [Verification tables](verification/) |
| Saved phase picks for waveform examples | [Phase-pick inputs](phase_picks/) |
| Candidate inputs with unresolved final selections | [Recovered tables](recovered/) |
| Exact figure/input requirements | [Figure checklist](../docs/figure_reproducibility_checklist.md) |

## Saved figure tables recovered from the server

| File | Rows | Content/status |
| --- | ---: | --- |
| `fig8_cc_stations.csv` | 8,160 | Compact saved-CC plot for station template `20230827T101023`; existing exporter retains 30-minute extrema and all CC windows >=0.55. These rows are plotting samples, not distinct earthquakes. |
| `recovered/figS3_lag_times_unverified.csv` | 71 | Byte-identical server lag-results candidate; 42 finite median lags. Not the verified final S3 input. |
| `recovered/lag_times_visual_review_257.csv` | 257 | Field-identical candidate from the author's Downloads, with all visual-review flags retained. Final S3 selection is unresolved. |

All recovered CSVs are below 5 MB. The expected final `figS3_lag_times.csv` is
not supplied because its source/selection is unresolved. The DAS CC table and
the amplitude table were subsequently recovered; the original 200-Hz input
was used for the amplitude calculation (see below). The station CC display
table still represents the earlier repeated-MILD cache, not the selected
five-unique-station run.
See `../docs/server_source_manifest.json` for source and destination hashes.

## Cable, stations and seismicity

| File | Content | Figure |
| --- | --- | --- |
| `Paradise2NisquallyEntrace_Channels.csv` | Location of each DAS channel | 1 |
| `Paradise2NisquallyEntrace_Channels_interp_direction.csv` | Same, with cable direction and lithology | 5, S6 |
| `mora-das-slope-100m.csv` | Same, with topographic slope (`slope_deg`) | 5, S6 |
| `Ashford-Paradise.csv` | Cable route used to locate channels | 1 |
| `MtRainier_seis.txt` | PNSN and CVO stations | 1 |
| `pnsn_event_export_20240613.csv` | Seismicity, 25 August 2023 to 11 June 2024 | 1 |
| `3firstmonths_newdistance_updatedsept28.csv` | 839 events with DAS visibility (`y`/`n`) | 6 |
| `3firstmonths_newdistance.csv` | Earlier version of the table above | not used |
| `MORADAS_20230827_10.csv` | ELEP picks on DAS, 27 August 2023, 10:00 to 11:00 | 7 |
| `das_vs_PNSNcatalog.csv`, `rainier_picks.txt` | Earlier working files | not used |

## `catalogs/`: three-month event catalogs (Figure S5)

| File | Rows | Content |
| --- | ---: | --- |
| `PhaseNet_DAS_PyOcto_candidates_778.csv` | 778 | DAS events before visual review |
| `PhaseNet_DAS_PyOcto_reviewed_514.csv` | 514 | DAS events kept after visual review |
| `PyOcto_five_stations_354.csv` | 354 | ELEP picks at CC.KAUT, UW.LON, CC.MILD, CC.PARA and UW.RER |
| `PyOcto_all_stations_1495.csv` | 1495 | ELEP picks at all stations |
| `TM_DAS_85.csv` | 85 | DAS template matching, CC > 0.07. Includes 19 artifacts on 16-17 November; 66 remain without them |
| `TM_stations_92.csv` | 92 | Current automatic station TM: KAUT, LON, MILD, PARA and RER once each; median + 15 MAD |
| `ComCat_regional_942.csv` | 942 | ComCat earthquakes, 45-48 N and 123-120 W. 216 are within 25 km |

Times are as produced. DAS times from 9 November 2023 onward are 16.1 s early; the
notebook applies the correction. Distances use 46.879967 N, 121.726906 W.

The original DAS, station-ML and reference collection came from
`phasepickerresults/` in [Mt-Rainier_DAS](https://github.com/velgueta/Mt-Rainier_DAS)
(commit `18c952a`). The station-TM CSV has since been replaced with the
completed five-unique-station run documented below. Only catalogs used in this
workflow are included here; GaMMA associations are not in this collection.

## `verification/`: check on station waveforms (Figure S5b)

Made with `ML/verify_station_events.py`.

| File | Content |
| --- | --- |
| `DAS_events_waveform_check.csv` | DAS events; `verdict` is `real` when stations show coherent arrivals |
| `station_events_waveform_check.csv` | Events found by the stations and not in ComCat or DAS |
| `noise_windows_null_test.csv` | Same test on 150 noise windows |

## Amplitude and phase-pick inputs recovered from the current server mount

- `fig5_S6_channel_amplitudes.csv`: 3,191 rows, 276,287 bytes; regenerated from
  the original 27 August 2023 10:10 UTC 200-Hz minute and source picks. Finite
  P/S/noise counts are 3,005/3,013/3,005. This uses the original calculation,
  including its 1.5-second window and 10-second noise offset.
- `phase_picks/ELEP_2023-08-27_10-10.csv`, `ELEP_2023-08-27_10-11.csv`,
  `ELEP_2023-08-27_10-33.csv`, `ELEP_2023-08-27_10-57.csv`: exact small input
  copies from the server, used by the recovered Figure 7 notebook.

The original data remain on the server. Only these small CSVs are distributed.
`../scripts/export_channel_amplitudes.py` reproduces the amplitude export from
external inputs; `../docs/channel_amplitudes_recovery.json` records provenance.

`fig8_cc_DAS.csv` contains 8,536 plotting samples (303,009 bytes). Its block
ordering and all original timestamps were verified; see
`../docs/das_cc_recovery.json`. Both Figure 8 inputs are present.

## Figure 1b original overlay layers

`fig1b_swarm_events.csv` (47 rows, 6,157 bytes) and
`fig1b_template_event.csv` (one row, 229 bytes) are byte-identical server input
copies used in the author's Map_seisRainier notebook. They can overlap the main
487-row catalog. Their plotting rows are not counts of additional earthquakes.
Input hashes and station/date accounting are in `../docs/figure1_map_inputs.json`.

## Station template-matching saved hits

`template_matching/station_TM_MAD15_hits.csv` combines 2,111 saved hits from
50 per-template MAD15 CSVs from the completed five-unique-station run,
preserving time/CC text and retaining `template_id` and `source_csv`.
Individual source hashes and the current configuration are in
`../docs/station_tm_five_unique_run.json`. The recovered 6-second merger selects
the same 92 detections as `catalogs/TM_stations_92.csv`; pandas versions may
introduce tiny CC serialization differences. The canonical catalog itself is
byte-identical to the new server CSV. It does not include manual additions
from the earlier weighting. The old catalog and 2,154-hit table remain in Git
history at commit `7857d41`.
Use `../template-matching/stations_near_fiber/reproduce_catalog.py` to regenerate
the selection without waveform access or correlation processing.
