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
| 5, S6 | `notebooks/Fig5_S6_amplitudes_from_csv.ipynb`, then `python scripts/compose_figure_s6.py` | Figure 5 PDF, S6 panel PDFs and `Figure_S6_amplitudes.pdf` |
| 6 | `notebooks/LDA-plots.ipynb` | `figures/lda_paperfourpanels_v4.png` and PDF |
| 8 (both panels) | `notebooks/Fig8_template_matching_from_csv.ipynb` | `figures/tem_dasystations_2.pdf` |
| S5 | `notebooks/FigS5_ML_TM_catalogs.ipynb` | `figures/S5_allmethods_25km_corrected.png` and PDF |

Figure 8b uses the original CSV plotting functions and threshold 0.55. Its table
retains 30-minute CC extrema and every above-threshold window; it is not an event
catalog. The notebook excludes the maximum/template from the red threshold
markers, leaving 58 windows. The DAS CSV is now also supplied: 8,536 plotting
samples, including 95 at or above 0.07 before excluding the template maximum.
The complete two-panel notebook has executed successfully.

Figure 6's existing portable notebook fixes the resampling seed. The recovered
server working notebook leaves it unset. Both use the same data-selection and
LDA settings; the input has only `y`/`n` visibility labels. Neither execution nor
matching the output filename certifies pixel equality to the submitted image.

The previous Figure S5 execution used the December manuscript's 25-km,
+/-7-second selection and reported 411 DAS groups and 230 five-station groups
in panel b. Those are recorded execution results, not a new run after the
station-TM catalog replacement. The notebook now reads the selected
five-unique-station CSV; its current outputs have not been regenerated here.
The full-network and five-station input catalogs contain 1,495 and 354 records;
those are different populations from the local panel-b groups. The notebook
retains the existing timing corrections, TM artifact exclusions and matching
rules. No scientific settings were changed during this collection.

## Inputs or final source versions still needed

| Figure | Remaining dependency |
| --- | --- |
| 1 | Author-confirmed manual assembly. Figure 1b code and all original input layers are accounted for; see figure1_map_accountability.md. Background/labels and final assembly are documented separately. |
| 2 | Identify traffic/snowplow panel sources or supplied assets and inputs. Bridge processing is present. Manual assembly does not require a combined notebook. |
| 3 | Recovered origin-time/strain notebook executed successfully with original server examples; waveforms remain external. |
| 4 | Exact September 1 UW.LON/DAS surface-event plot source and waveform examples. |
| 5, S6 | Table and plotting now recovered; source uses 10-second noise offset versus 5 seconds in the December text. No value was changed to resolve that discrepancy. |
| 7 | Origin-time code and four pick CSVs now recovered; external waveforms remain external. The one-second first-panel reference/caption difference is preserved and documented. |
| 8 | Both CC CSVs now recovered; full notebook executed and timing provenance recorded. |
| 9 | Identify the plotted CCF/ACF/weather panel sources or assets and derived inputs. Processing is present; final assembly can be manual. |
| S1 | External DAS/seismometer waveform examples. |
| S2 | Cited construction illustration, rather than a numerical calculation. |
| S3 | Verified final lag table and manual-selection rule. Saved candidates are separate below. |
| S4 | External example waveforms; plotting script is present. |
| S7 | Cited Fiske geological map. |
| S8 | Seventeen original tiles located on the Mac. Cable CSV is already present. Paths made configurable and a stray-name typo fixed; native-resolution computation not rerun in this pass. |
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

## Current archive paths and recovered waveform notebooks

`notebooks/plot-regionalandlocal-quakes-paper.ipynb` and
`notebooks/Fig7_ELEP_phase_picks.ipynb` recover the server's origin-time/strain
plotting variants. Set `RAINIER_RAW_ROOT` to the archive root. The current server
root is `/1-fnp/petasaur/jbod1/rainier`, not the obsolete `p-jbod1` spelling.
They write into `figures/` and leave the original HDF5 inputs read only.

The amplitude table is now present and its notebook has executed successfully.
The calculation intentionally preserves the source's use of raw arrays and
10-second noise offset; it does not silently adopt the display bandpass or the
5-second offset described in the manuscript. Source/input/output hashes are in
`channel_amplitudes_recovery.json`. The S6 assembly changes page layout and
lettering only, preserving the three input panel PDFs and all measurements.

The Figure 3 and Figure 7 notebooks have both executed successfully on the
server using their original waveform minutes (about 31 and 42 seconds). Their
outputs were written only to a temporary folder and previews were inspected.
The original first-panel reference time in Figure 7 remains unchanged.

### Re-exporting the recovered tables

```bash
python scripts/export_channel_amplitudes.py --raw /path/to/decimator_2023-08-27_10.10.00_UTC.h5 --picks text-file/phase_picks/ELEP_2023-08-27_10-10.csv --output text-file/fig5_S6_channel_amplitudes.csv
```

The DAS exporter takes `--raw-root` (the 50-Hz year directory), `--cache`,
`--timestamps` and `--output`. Exact server inputs and hashes are in
`das_cc_recovery.json`. It reads only raw-file timestamps/metadata and saved CC
arrays, verifies the mapping, and writes a small table. It stops on an unresolved
length or timestamp mismatch. No association or correlation run is repeated.

For S8 set `RAINIER_LIDAR_DIR` to the external tile directory. The source
`buffer_m = 100`, projection, merge, slope and sampling settings are preserved.
Raw GeoTIFFs are excluded from the repository; `lidar_input_inventory.json` lists
the 17 located files. Plot/derived outputs now go to `figures/`, not Downloads.

## Author-assembled panels

The author clarified that panels were sometimes prepared separately by Veronica
and Manuelka, then merged. Figure 1b is confirmed as Veronica's Map_seisRainier
contribution. Manual assembly is not treated as requiring a missing combined
notebook. See `panel_assembly_provenance.md` for confirmed versus unassigned
contributions and `figure1_map_accountability.md` for the audited map chain.
