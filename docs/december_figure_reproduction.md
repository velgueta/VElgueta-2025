# Reproducing the December manuscript figures

The reference is the author's `Overleaf_December2026` export containing
`main_December26.tex` and `supplement_December26.tex`. The inventory covers the
**nine active main figures and nine active supplementary figures**. Unused image
versions and commented-out figure environments are excluded. Archive, manuscript
and referenced-image SHA-256 hashes are recorded in
`december_manuscript_provenance.json` and `december_figure_inventory.csv`.

This PR collects the available sources and small tables. It does **not** claim
that all 18 final figures can yet be regenerated. Refer to the per-figure status
instead of treating a related working notebook as a verified final source.

## Figures runnable from the supplied CSVs

Install `requirements.txt`, open Jupyter from the repository, and run all cells in:

| Figure | Notebook | Output |
| --- | --- | --- |
| 6 | `notebooks/LDA-plots.ipynb` | `figures/lda_paperfourpanels_v4.png` and PDF |
| 8b only | `notebooks/Fig8_station_panel_from_csv.ipynb` | `figures/Fig8_station_panel_from_csv.pdf` |
| S5 | `notebooks/FigS5_ML_TM_catalogs.ipynb` | `figures/S5_allmethods_25km_corrected.png` and PDF |

Figure 8b uses the original CSV plotting functions and threshold 0.55. Its table
retains 30-minute CC extrema and every above-threshold window; it is not an event
catalog. The notebook excludes the maximum/template from the red threshold
markers, leaving 58 windows. The full two-panel Figure 8 still needs the DAS CSV.

Figure 6's existing portable notebook fixes the resampling seed. The recovered
server working notebook leaves it unset. Both use the same data-selection and
LDA settings; the input has only `y`/`n` visibility labels. Neither execution nor
matching the output filename certifies pixel equality to the submitted image.

Figure S5 runs unchanged with the December manuscript's 25-km, +/-7-second
selection. It reports 411 DAS groups and 230 five-station groups in panel b.
The full-network and five-station input catalogs contain 1,495 and 354 records;
those are different populations from the local panel-b groups. The notebook
retains the existing timing corrections, TM artifact exclusions and matching
rules. No scientific settings were changed during this collection.

## Inputs or final source versions still needed

| Figure | Remaining dependency |
| --- | --- |
| 1 | Final background/annotations and assembly of the two map panels; panel source code is present. |
| 2 | Exact traffic and snowplow plotting sources plus waveform examples. Bridge processing is present. |
| 3 | Original waveform examples and verification of final panel composition. |
| 4 | Exact September 1 UW.LON/DAS surface-event plot source and waveform examples. |
| 5, S6 | Final per-channel `fig5_S6_channel_amplitudes.csv`, including P, S and noise RMS values. |
| 7 | Verified final `origintime_v6` plotting version and waveform/pick inputs. Related four-example code exists. |
| 8a | `fig8_cc_DAS.csv` with verified block-to-time mapping for the intended template. |
| 9 | Final CCF/ACF/weather composite source and its derived inputs; correlation-processing code is present. |
| S1 | External DAS/seismometer waveform examples. |
| S2 | Cited construction illustration, rather than a numerical calculation. |
| S3 | Verified final lag table and manual-selection rule. Saved candidates are separate below. |
| S4 | External example waveforms; plotting script is present. |
| S7 | Cited Fiske geological map. |
| S8 | External lidar raster; plotting notebook is present. |
| S9 | Exact September 1 spectrogram plot source and waveform input. |

Waveforms are external: https://dasway.ess.washington.edu/mora/index.html.
Raw `.h5`, `.mseed`, waveform arrays and large rasters are not added to this PR.
The recovered processing scripts retain server paths and were not executed.
They are preserved working sources, not ready-to-run portable figure entry points.

## S3 saved candidates are not final inputs

- `text-file/recovered/figS3_lag_times_unverified.csv`: 71-row server table,
  byte-identical; 42 finite median lags.
- `text-file/recovered/lag_times_visual_review_257.csv`: 257-row table found in
  the author's Downloads, with original visual-review flags retained and line
  endings normalized to LF. Every parsed field was checked against the original.

Neither is silently selected as `text-file/figS3_lag_times.csv`. The existing S3
notebook drops missing lags; an older source also filters `0 < median_lag <= 12`.
These choices differ. Compatibility of the 71-row table was tested in a temporary
copy, but the final paper's point selection has not been verified. Resolving this
requires the final source, not an inferred rule applied to the candidates.

## Template-selection radius clarification

The recovered DAS driver queries ComCat for template candidates within 35 km of
the summit (46.879967 N, 121.726906 W). This is a template query, not the 25-km
evaluation region. The December manuscript specifies 25 km; the author reports
that using 25 km gives the same template count. That equivalence has not been
independently recalculated here and is not treated as evidence of changed
detection results. The recovered code is preserved. It also has 2-10 Hz and
18 x MAD settings, whereas the December text describes 2-9 Hz and 20 x MAD.
These configuration versions remain documented without editing the science.

See `server_recovery_report.md` for the search scope and `server_source_manifest.json`
for exact source paths, hashes, transformations and completed validation.
