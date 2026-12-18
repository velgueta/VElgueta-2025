# Documentation

[Repository home](../README.md) · [Figure notebooks](../notebooks/README.md) · [Event catalogs](../text-file/catalogs/README.md)

## Reproduce the current results

| Guide | Purpose |
| --- | --- |
| [Reproduction guide](REPRODUCING_RESULTS.md) | Installation, a short CSV-based workflow and external data requirements. |
| [Figure notebook index](../notebooks/README.md) | One designated entry point per figure or panel. |
| [Complete figure checklist](figure_reproducibility_checklist.md) | Status and remaining inputs for nine main and nine supplementary figures. |
| [Detailed figure instructions](december_figure_reproduction.md) | Output filenames and settings of the December manuscript workflows. |
| [Catalog guide](../text-file/catalogs/README.md) | Catalog populations, review status, time conventions and the selected station CSV. |
| [Data guide](../text-file/README.md) | Cable, pick, amplitude, correlation and verification tables. |

## Current station template matching

Use the [five-unique-station workflow](../template-matching/stations_near_fiber/README.md)
and [selected 92-detection CSV](../text-file/catalogs/TM_stations_92.csv).

- [Completed-run record](station_tm_five_unique_run.json): executed code hashes,
  all 50 hit-table hashes, settings and full-run validation.
- [Workflow recovery manifest](station_template_matching_recovery.json): current
  configuration and explicitly historical previous configuration.
- [Source manifest](server_source_manifest.json): repository paths and hashes;
  validation checkpoints are chronological.

## Figure inputs and provenance

| Files | Content |
| --- | --- |
| [Figure inventory](december_figure_inventory.csv), [manuscript provenance](december_manuscript_provenance.json) | December Overleaf asset names and reference hashes. |
| [Figure 1 map accountability](figure1_map_accountability.md), [input manifest](figure1_map_inputs.json) | Map inputs, station accounting and panel provenance. |
| [Panel assembly](panel_assembly_provenance.md) | Separately prepared panels and final artwork assembly. |
| [Amplitude recovery](channel_amplitudes_recovery.json) | Source input, measurement settings and documented text/code differences. |
| [DAS CC recovery](das_cc_recovery.json) | Legacy DAS CC ordering and timestamp validation. |
| [Lidar inventory](lidar_input_inventory.json) | External input tiles for Figure S8. |

## Historical investigations

These records preserve earlier collection and validation work. They do not
replace the current run record above.

- [Current versus retained code](current_figure_code.md): replacement policy and
  distinct exploratory workflows.
- [Server recovery report](server_recovery_report.md): chronological recovery
  findings and unresolved source/caption differences.
- [Earlier 92-event provenance audit](station_tm_92_provenance.md) and
  [machine-readable audit](station_tm_92_provenance.json): the repeated-MILD
  catalog retained in Git history at `7857d41`.
- [Short upstream comparison](station_tm_upstream_validation.json): a bounded
  comparison of the earlier and five-station correlations, before the full rerun.
