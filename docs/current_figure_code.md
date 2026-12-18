# Current paper code and historical versions

Use the [18-figure checklist](figure_reproducibility_checklist.md) to choose the
entry point for each December manuscript figure. The presence of other code in
the repository does not make it part of the current reproduction workflow.
Incomplete figures remain explicitly identified in that checklist.

## Direct replacements

| Figure | Current entry point | Treatment of the earlier version |
| --- | --- | --- |
| 3 | `notebooks/plot-regionalandlocal-quakes-paper.ipynb` | Updated in place with the recovered, tested origin-time/strain version. The older phase/minute-time version remains in Git history. The temporary `Fig3_earthquake_waveforms.ipynb` copy is not retained as a second entry point. |
| 8 | `notebooks/Fig8_template_matching_from_csv.ipynb` | The tested full two-panel notebook supersedes the temporary station-only notebook added during collection. Only the full notebook is retained as the CSV plotting entry point. |

These changes reuse code already tested during collection. They do not introduce
new scientific settings or a new processing run. Existing current-paper files
such as `LDA-plots.ipynb`, `Map_seisRainier.ipynb` and `LIdar-map.ipynb` are also
updated in place rather than duplicated under another versioned name. Their
individual validation status is recorded in the checklist.

## Distinct workflows retained

| Files | Why they remain separate | Use for the current paper |
| --- | --- | --- |
| `notebooks/Phasepicking-plots.ipynb` and `notebooks/Fig7_ELEP_phase_picks.ipynb` | The older notebook also cleans pick tables and explores an avalanche and other plotting variants. The Figure 7 notebook isolates the recovered final-panel calculation and its inputs. Replacing the whole exploratory notebook would discard other work. | Use only `Fig7_ELEP_phase_picks.ipynb` for Figure 7. The mixed notebook is retained as historical context. |
| `notebooks/plotroad_plusamplitudes.ipynb`, `notebooks/plotroad_plusamplitudes_revision_review.ipynb`, `scripts/export_channel_amplitudes.py` and `notebooks/Fig5_S6_amplitudes_from_csv.ipynb` | The legacy notebook, expanded raw-waveform analysis, compact exporter and CSV plotter have different roles. The exporter preserves the expanded notebook's calculation cells; the CSV plotter consumes the resulting measurements. | Use the CSV plotter for Figures 5/S6 and `scripts/compose_figure_s6.py` for S6 assembly. Use the exporter only when regenerating the table from external inputs. The older notebooks are not additional figure entry points. |
| `template-matching/server_sources/`, `notebooks/server_sources/` and the historical/review TM drivers | These preserve recovered source evidence and different processing configurations or cache-based plotting. They are not interchangeable updated copies of the CSV plotting workflow. | Use the full Figure 8 CSV notebook. The two export scripts are documented data-preparation helpers; the drivers are not required to rerun the saved-result figure. Their recorded parameter differences remain unchanged. |
| Other historical code not listed in the checklist | It may serve other analyses or earlier manuscript versions. | Retained; not presented as current-paper reproduction code. |

Source paths, hashes and transformations are in `server_source_manifest.json`.
Historical validation checkpoints in that manifest describe the collection in
time order; later entries record recovery of inputs that were initially missing.
No original Mac or server source file was moved, replaced or deleted.
