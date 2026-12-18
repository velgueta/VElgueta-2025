# VElgueta-2025

Code, data tables and figures for the paper:

> Gaete-Elgueta, V. et al. *Distributed Acoustic Sensing on Telecommunication Fiber for Complementary, High-Resolution Seismic Monitoring at Mount Rainier.* Submitted to Seismica.

![Banner](banner.png)

## Structure

```text
text-file/          CSV and txt tables used by the figures (see text-file/README.md)
  catalogs/         three-month DAS, station, template-matching and ComCat catalogs
  verification/     check of the events on station waveforms
notebooks/          plotting notebooks and panel sources, plus picking and association
ML/                 phase picking and event verification
template-matching/  template creation and matching
cc/                 cross-correlation and autocorrelation
bridge/             bridge resonance
figures/            output of the notebooks
```

## How to run

```bash
pip install -r requirements.txt
jupyter lab
```

Choose a current figure entry point from the checklist below. For entries with
the required inputs available, open that notebook and choose **Run All**.
Figures are written to `figures/`. Other historical or exploratory notebooks
are retained separately and are not a general Run All workflow.

## Figures

The figure list is anchored to the December Overleaf export. Start with the
[18-figure code/input checklist](docs/figure_reproducibility_checklist.md), then
[`docs/december_figure_reproduction.md`](docs/december_figure_reproduction.md)
for all 18 active figures, exact referenced asset names, runnable notebooks and
remaining dependencies. The complete inventory and reference hashes are included.
This branch is a collection in progress, not a claim that every final figure is
already reproducible.

See [current code and historical versions](docs/current_figure_code.md) for the
replacement policy: update direct successors in place, retain unrelated work,
and use one designated plotting entry point per figure (shared for Figures 5/S6).

**From CSV**: runs with the tables in this repository.
**Needs table**: the plotting code is here, but one table still has to be added.
**Needs waveforms**: draws DAS or seismometer data, which are in the data archive and not in this repository.

| Figure | Code | Status |
| --- | --- | --- |
| 1a Cable orientation | `notebooks/Locate_Cable_Paradise-Ashford.ipynb` | From CSV (without the satellite background and labels) |
| 1b Seismicity | `notebooks/Map_seisRainier.ipynb` | Panel source and all inputs documented; downloads topography via GMT; see map accountability |
| 2a, 2b Traffic, snowplow | | Needs waveforms, code not included |
| 2c Bridge resonance | `bridge/resonances-computing.py`, `bridge/Bridge_plot.ipynb` | Needs waveforms |
| 3 Earthquake types | `notebooks/plot-regionalandlocal-quakes-paper.ipynb` | Recovered origin-time/strain code; external waveforms |
| 4 Surface event | | Needs waveforms, code not included |
| 5 Parameters along the cable | `notebooks/Fig5_S6_amplitudes_from_csv.ipynb` | From recovered CSV; original noise setting documented |
| 6 Detectability | `notebooks/LDA-plots.ipynb` | From CSV |
| 7 ELEP picks | `notebooks/Fig7_ELEP_phase_picks.ipynb` | Recovered origin-time code and picks; external waveforms; one-second caption difference preserved |
| 8 Template matching | `notebooks/Fig8_template_matching_from_csv.ipynb` | From both recovered CSVs; full two-panel notebook executed |
| 9 Noise correlations | `cc/` | Processing present; plotted panel sources/derived inputs and assembly provenance remain to identify |
| S1 Time calibration | `notebooks/CC-DASchannels-seismometers.ipynb` | Needs waveforms |
| S2 Cable burial | | Diagram |
| S3 Lag over time | `notebooks/FigS3_lag_from_csv.ipynb` | Two saved candidates kept under `text-file/recovered/`; final table/filter selection unresolved |
| S4 New event | `template-matching/plot_new_event_S4.py` | Needs waveforms |
| S5 DAS and stations, three months | `notebooks/FigS5_ML_TM_catalogs.ipynb` | From CSV |
| S6 RMS amplitudes | `notebooks/Fig5_S6_amplitudes_from_csv.ipynb`, `scripts/compose_figure_s6.py` | From recovered CSV; complete panel assembly included |
| S7 Geological map | | Map from Fiske et al. (1964) |
| S8 Lidar | `notebooks/LIdar-map.ipynb` | Code and all 17 external lidar tiles located; execution pending |
| S9 Surface event spectrogram | | Needs waveforms, code not included |

`fig5_S6_channel_amplitudes.csv` can be regenerated with
`scripts/export_channel_amplitudes.py`, which preserves the calculation from
`notebooks/plotroad_plusamplitudes_revision_review.ipynb` and reads external
waveforms and picks. The station table was exported with
`template-matching/export_cc_timeseries.py`; the DAS table was exported with
`template-matching/export_legacy_das_cc.py` after verifying every original
timestamp and the original incomplete-window rule. Both inputs are now included.

The recovered [station template-matching pipeline near the fiber](template-matching/stations_near_fiber/README.md)
includes the correlation driver, MAD15 detector and 6-second consolidation
linked to the current 92-detection station catalog. The completed three-month
run uses KAUT, LON, MILD, PARA and RER once each, with the unchanged median +
15 MAD detection rule. The canonical CSV and compact 2,111-hit table replace
the earlier repeated-MILD results; earlier versions remain in Git history.
Saved hits reproduce the selection without rerunning correlations. See
[`docs/station_tm_five_unique_run.json`](docs/station_tm_five_unique_run.json).
The Figure 8 station CC display table still represents the earlier cache;
this catalog update does not regenerate manuscript figures.

The 17 December collection added the station CC table, saved lag candidates,
and the server TM driver/helper snapshot. See
[`docs/server_recovery_report.md`](docs/server_recovery_report.md) for recovered
files, original paths, unresolved figure dependencies and source/caption
discrepancies. Scientific settings were preserved; the presence of a related
working notebook does not certify it as the final submitted plotting version.

See [`docs/figure1_map_accountability.md`](docs/figure1_map_accountability.md) for
the Figure 1b source/input audit and
[`docs/panel_assembly_provenance.md`](docs/panel_assembly_provenance.md) for the
author-confirmed workflow of separately prepared and assembled panels. A single
combined notebook is not required for manually assembled artwork.

## Data

Waveforms: https://dasway.ess.washington.edu/mora/index.html

## Citation

Please cite the paper above and this repository: https://doi.org/10.5281/zenodo.15724911

The current 200-Hz archive mount is `/1-fnp/petasaur/jbod1/rainier`
(the historical `p-jbod1` path is obsolete). Set `RAINIER_RAW_ROOT` when using
another archive mount. The amplitude table was regenerated from one original
minute, using the preserved 1.5-second windows and 10-second noise offset. See
`docs/channel_amplitudes_recovery.json`; the December text describes a different
5-second noise offset, which was not substituted.
