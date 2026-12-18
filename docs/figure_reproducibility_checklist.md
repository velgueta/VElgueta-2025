# Paper figure reproducibility checklist

Scope: the nine main and nine supplementary figures in the December Overleaf
export. This checklist uses the existing collection only; no additional file
search was performed for this update.

**Current catalog update:** the station-TM CSV now contains the selected
five-unique-station result. The earlier successful S5 execution predates this
replacement; its outputs have not been regenerated. The Figure 8 station CC
display table still comes from the earlier repeated-MILD cache. See the
[catalog guide](../text-file/catalogs/README.md) and [current run record](station_tm_five_unique_run.json).

**Tested** means the listed code has executed with the stated inputs. It does
not certify pixel-identical artwork or resolve the source/caption differences
listed below. **Pending validation** means code exists, but its final execution
has not been checked. **Unidentified** means the final source has not been
identified in the current collection, not that it does not exist.

Raw waveforms and lidar can remain outside GitHub. Their locations and exact
inputs must be documented. Manually assembled figures are checked panel by
panel; they do not require one combined notebook.

Only the plotting entry points below are designated for the current manuscript.
The [code/version guide](current_figure_code.md) explains direct replacements,
retained historical notebooks and separate table-generation helpers.

## Main figures

| Figure | Subject | Code in the repository | Inputs accounted for | Status / remaining work |
| --- | --- | --- | --- | --- |
| 1 | Cable and seismicity maps | `notebooks/Locate_Cable_Paradise-Ashford.ipynb`; `notebooks/Map_seisRainier.ipynb` | Cable/GPS/tap tables and all five Figure 1b inputs are present. | **Partial.** Figure 1b source/input audit completed; GMT rendering not repeated here. Record the final Figure 1a background/annotations and manual assembly provenance. See `figure1_map_accountability.md`. |
| 2 | Traffic, snowplow and bridge | `bridge/resonances-computing.py`; `bridge/Bridge_plot.ipynb` for 2c | Bridge processing is present; exact waveform/derived inputs have not been validated for final reproduction. | **Partial.** Identify the final 2a/2b panel sources and inputs; validate the bridge panel inputs. Manual assembly is acceptable. |
| 3 | Local, volcanic and regional earthquakes | `notebooks/plot-regionalandlocal-quakes-paper.ipynb` | Original 200-Hz waveform examples located on the server; archive root configurable. | **Tested with external data.** No raw waveforms are included in GitHub. |
| 4 | September 1 surface event | Final plotting source unidentified. | Final DAS/UW.LON input selection not verified. | **Incomplete.** Identify the final panel code/workflow and exact waveform inputs. |
| 5 | Cable parameters and earthquake amplitudes | `notebooks/Fig5_S6_amplitudes_from_csv.ipynb` | `text-file/fig5_S6_channel_amplitudes.csv`, cable and slope tables are present. | **Tested from CSV.** Resolve the documented noise-offset difference with the text. |
| 6 | Detectability / LDA | `notebooks/LDA-plots.ipynb` | `text-file/3firstmonths_newdistance_updatedsept28.csv` is present. | **Tested from CSV.** The portable notebook fixes the resampling seed. |
| 7 | ELEP phase-pick examples | `notebooks/Fig7_ELEP_phase_picks.ipynb` | Four original pick CSVs in `text-file/phase_picks/`; original waveform minutes located on the server. | **Tested with external data.** Resolve the documented one-second reference/caption difference. |
| 8 | DAS and station template matching | `notebooks/Fig8_template_matching_from_csv.ipynb` | Both `text-file/fig8_cc_DAS.csv` and `text-file/fig8_cc_stations.csv` are present. | **Tested from CSV**, both panels. Export/timing provenance is documented. |
| 9 | CCF, ACF and weather comparison | `cc/calc_ccf.py`; `cc/calc_acf.py` for processing | Final plotted correlation results and weather inputs not accounted for. | **Partial.** Identify the underlying panel sources/derived data and weather source. A combined notebook is not required. |

## Supplementary figures

| Figure | Subject | Code in the repository | Inputs accounted for | Status / remaining work |
| --- | --- | --- | --- | --- |
| S1 | DAS/seismometer time calibration | `notebooks/CC-DASchannels-seismometers.ipynb` | Uses external DAS and station waveforms. Exact final input configuration/execution has not been validated. | **Code present; pending validation.** Confirm/configure the example inputs and run the final plotting cells. |
| S2 | Cable-burial construction drawing | Not applicable: external illustration. | `Figures_supp/trench_mora.pdf` exists in the Overleaf export. | **External artwork.** Document the source/citation and how the source asset will be supplied or referenced from GitHub. |
| S3 | Lag through time | `notebooks/FigS3_lag_from_csv.ipynb` | Candidate tables are in `text-file/recovered/`; the verified final `text-file/figS3_lag_times.csv` is not supplied. | **Incomplete.** Identify the final lag table and actual selection/review rule matching the paper. |
| S4 | Additional earthquake example | `template-matching/plot_new_event_S4.py` | Uses external DAS and station waveforms. Final input configuration/execution has not been validated. | **Code present; pending validation.** Confirm/configure the example inputs and run the script. |
| S5 | Three-month ML/TM/network comparison | `notebooks/FigS5_ML_TM_catalogs.ipynb` | Required catalogs in `text-file/catalogs/` and checks in `text-file/verification/` are present. | **Previously tested from CSV; regeneration with the updated station-TM catalog pending.** |
| S6 | RMS amplitudes, slope and lithology | `notebooks/Fig5_S6_amplitudes_from_csv.ipynb`; `scripts/compose_figure_s6.py` | Same amplitude, cable and slope tables as Figure 5. | **Tested from CSV**, including single-PDF panel assembly. Resolve the same noise-offset difference as Figure 5. |
| S7 | Geological map | Not applicable: cited external map. | `Figures_supp/geology_map.pdf` exists in the Overleaf export; source is Fiske et al. (1964). | **External artwork.** Document the source/citation and source-asset access for GitHub. |
| S8 | Lidar and cable map | `notebooks/LIdar-map.ipynb` | All 17 external GeoTIFFs located on the Mac; the cable CSV is present and input inventory recorded. | **Code and inputs available; pending validation.** Native-resolution processing has not been rerun. |
| S9 | Surface-event spectrograms | Final plotting source unidentified. | Exact final waveform/processing selection not verified. | **Incomplete.** Identify the final source and its inputs/settings. |

## Items to resolve before calling the GitHub release complete

1. **Missing/unidentified final panel sources or data:** Figure 2a/2b,
   Figure 4, Figure 9 panels/weather, and Figure S9.
2. **Missing verified final table/selection:** Figure S3.
3. **Existing code requiring final execution/input validation:** Figure 1
   maps/assembly, S1, S4 and S8. These are distinct from missing code.
4. **External artwork provenance/access:** S2 and S7.
5. **Source/text reconciliation:** Figure 5/S6 code uses a 10-second pre-P
   noise offset while the text says 5 seconds; Figure 7's first reference is
   10:10:23 UTC while its caption says 10:10:24. Other recorded configuration
   differences remain in the recovery report. No scientific parameters were
   changed to remove these differences.

Seven figures have executed successfully: **3, 5, 6, 7, 8, S5 and S6**.
The remaining entries distinguish absent final sources, unvalidated execution
and external artwork so that file recovery can be targeted after author review.

Detailed input hashes and settings remain in `december_figure_inventory.csv`,
`server_source_manifest.json`, `figure1_map_inputs.json` and the recovery reports.
