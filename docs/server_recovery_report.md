# Server figure-source recovery

Date: 17 December 2026. Branch: `figures-csv-docs`.
Starting commit: `a0e554cb60c087862258508b20e1e80be9c178b3`.

## Scope and safeguards

The server was accessed as `velgueta` on `sermeq.ess.washington.edu`. Source
folders under `/home/velgueta/notebooks`, `/1-fnp`, `/data`, and `/auto` were read
only. The only server output was a new CSV in
`/tmp/velgueta_figures_csv_docs_20261217/`. No source notebook was executed in
place, and no source file was moved, modified, or deleted. No raw waveforms,
HDF5 files, miniSEED files, NumPy waveform arrays, or embedded notebook outputs
were added. Each added CSV is smaller than 5,000,000 bytes.

The search started with saved files, bounded project-directory inventories, and
notebook source cells. It covered the RainierDas and project_Mt-Rainier_DAS
projects, relevant NoiseDas examples, Rainier scratch review/shift-time folders,
and both the older data4 and current data2 TM result locations. It was not an
exhaustive scan of the server's raw-data mounts. A missing item below means it
was not recovered with verified provenance in this search.

## Recovered and added

| Item | Result | Verification/status |
| --- | --- | --- |
| Figure 8 station table | `text-file/fig8_cc_stations.csv` | 8,160 rows, 285,612 bytes; exported from 1,463,482 finite saved CC windows for template `20230827T101023` using the existing repository exporter and threshold 0.55. Local and remote CSV hashes agree. |
| Figure S3 saved input | `text-file/recovered/figS3_lag_times_unverified.csv` | Byte-identical copy of the 71-row table in the server's `shift-time` folder; 42 rows have a finite median lag. No manual corrections, estimated values, or extra row filters were introduced. Final plot/filter choice remains unresolved below. |
| S3 manual-review candidate | `text-file/recovered/lag_times_visual_review_257.csv` | Field-identical 257-row table found in the author's Downloads during the December audit; original review flags retained, final plotting selection unverified. |
| Station CC plot source | `notebooks/server_sources/Station_template_CC_plot.ipynb` | Original station plotting cell recovered; only output PNG location redirected into the repository. |
| DAS TM driver and helpers | Four `.py` files in `template-matching/server_sources/` | Same-directory server snapshot; comments removed, one error message translated, and one helper/import renamed to English. Python ASTs otherwise unchanged apart from docstring trailing whitespace. Not executed as a processing job. |

Source paths, source hashes, transformations and destination hashes are recorded
in `server_source_manifest.json`. The station export used only saved correlation
results. A 100-file sample took approximately 0.038 seconds before export; the
export command had a 25-minute hard limit and completed. A separate DAS alignment
inspection was limited to 90 seconds. No job longer than 30 minutes was launched.

## Missing or unresolved

### Figures 5/S6: final channel-amplitude table

`fig5_S6_channel_amplitudes.csv` was not found. The server has
`project_Mt-Rainier_DAS/Notebooks/combined_data_with_amplitude.csv`, but this is an
older 3,190-row table: all `AmplitudeN`, `AmplitudeN_corr`, and `Noise` values are
missing. It is not equivalent to the expected `rms_P`, `rms_S`, `rms_N`, `R_km`
table and was not substituted.

The preserved phase-pick-based amplitude notebook and its pick CSV were located.
Its configured raw input
`/1-fnp/petasaur/p-jbod1/rainier/2023/08/27/decimator_2023-08-27_10.10.00_UTC.h5`
was absent at that path and at four known drive1 aliases checked. This does not
establish that no copy exists elsewhere. A 50-Hz input from a different workflow
was not substituted for that input. No RMS values were invented from the figures
or from a different window-selection method.

The preserved notebook also has comments describing 1-second windows and a
5-second noise offset, while its executable settings are `win = 1.5` and
`noise_off = 10`. These settings were not changed. Its displayed 1-9 Hz filtered
array and the `raw` array used for window extraction are distinct variables;
filtering must not be inferred merely from the display cell.

### Figure 8: DAS table

`fig8_cc_DAS.csv` was not found as a saved table. Legacy DAS correlations for the
27 August 2023 10:10 template were located under both data4 and data2. The current
data2 cache is:

```
/data/data2/veronica-rainier/cc_results/CC_5sec-tem_2023-08-23_21.00-2023-11-23_21.00/2023-08-27_10-10-23.740000
```

It contains 125,811 `corrs_<index>_.npy` arrays, with indices ranging from 0 to
129,048 and gaps. A separate timestamp file has 387,097,413 entries. A bounded
scan inspected 48,582 arrays, each with 3,000 values, before stopping at 90
seconds. A complete exact mapping between cache blocks and original timestamp
segments was not verified. The legacy helper also concatenates unsorted directory
entries and truncates its timestamp vector. Assigning times using array position,
continuous-minute assumptions, or the station exporter's dictionary schema would
therefore be unjustified. No DAS CSV was generated by guessing that mapping.

A self-describing saved dictionary cache was also seen for a different template
(`20230825T060139`). It was not substituted for the intended 10:10 template.

### Figure S3: saved-source and filter discrepancy

The added table is copied from:

```
/data/data4/veronica-scratch-rainier/shift-time/all-quakes-3months-nofilter-034.csv
```

The repository's S3 CSV plot drops missing median lags. The older cross-correlation
notebook additionally filters to `0 < median_lag <= 12` before plotting. These
are different selections. A separate file with the same basename in
`/home/velgueta/notebooks/` has 257 rows and different results, while
`results_lag_times_PARA_0.35.csv` has 31 rows and a different threshold. The saved
tables were not combined and no source was silently overwritten. The 71-row table passed a plotting compatibility check in a temporary copy.
Both candidates are stored under `recovered/`, and neither is installed as the
final `figS3_lag_times.csv` input. No final point selection is inferred.

### Exact plotting versions still not verified

| Figure | Search result |
| --- | --- |
| 2a traffic / 2b snowplow | `RainierDas/Notebooks/MORA-PLOTS.ipynb` and `Visualizationwaveforms-Rainier.ipynb` contain related waveform display examples. Their active February examples use 2-10 Hz, whereas the supplied caption describes 1-10 Hz traffic and a five-minute 1.5-5 Hz snowplow panel. The exact pair of panels was not verified. |
| 4 surface event | `DAS+seimo-crosscorrelation-surface event.ipynb` and `DAS+seimo-crosscorrelation-surfaces_events.ipynb` contain related batch/plotting code. Their configured dates, station choices and filters do not establish the exact 1 September 2023 03:40:19 UTC UW.LON panel described in the caption. |
| 9 noise correlations | Rainier correlation processing is already in `cc/`. NoiseDas plotting examples were located, but `src/plot_moveout.py` points to a Melbourne example and uses 1-10 Hz; it was not relabeled as the Rainier 0.5-10 Hz panel. The final cross-correlation/autocorrelation/weather composite plotting source was not recovered. |
| S9 surface-event spectrogram | No verified plotting source for the captioned 1 September event was recovered. Other surface-event and SSA examples were not substituted. |

These related working notebooks were not added as purported final figure
reproductions. Their existence is reported so the author can identify the final
versions without rerunning months of processing.

## Other scientific discrepancies preserved

- The recovered DAS TM driver uses 2-10 Hz, a 35-km template query, five-second
  templates and channels `[0, 2500)`. Its result helpers use 18 x MAD. The supplied
  December manuscript describes 2-9 Hz, a 25-km template query and 20 x MAD. The
  author reports the 25-km query gives the same template count; the radius is not
  treated as evidence of changed detection results. Source settings were preserved.
- The branch's existing S5 notebook already selects each bar using that catalog's
  own epicenters within 25 km, with one-to-one matching at +/-7 seconds. Running
  it unchanged gives 411 DAS groups (178 in ComCat, 15 shared local ML, 103 with
  station support, 115 DAS-only) and 230 five-station groups (127 in ComCat,
  15 shared local ML, 88 station-only). These agree with the current December manuscript paragraph
  (the historical 413/244 paragraph is superseded). This collection task changed
  neither the notebook's scientific selection nor the manuscript numbers.
- The S3 and station-CC sources are recovered versions with distinct provenance;
  finding a file is not proof that it generated the submitted final figure.

## Validation and publication

Validation completed in a temporary repository copy: all code cells of the
existing S3 and S5 CSV notebooks ran, and the existing Figure 8 station plotting
functions ran with the recovered table. S3 reads 42 finite median lags; its
existing lower y-limit can hide negative values, and was not altered. The
station panel shows 58 threshold windows after excluding its maximum as the
template; these are not 58 independent earthquakes. The recovered source
notebook passed schema/syntax checks, recovered Python sources passed AST
comparison with only documented non-scientific differences, and all manifest
hashes and CSV size checks passed. Full details are in the manifest.

Recovered waveform/matching drivers were not imported or run. The Figure 6 notebook and new standalone Figure 8 station-panel notebook also
executed successfully in a temporary copy. The station notebook uses the
existing CSV plotting functions unchanged. Full Figure 8 remains dependent on its missing DAS table; Figures 5/S6 remain dependent
on their missing final amplitude table.

Changes are prepared locally on `figures-csv-docs`. Review the complete file list
before any push. This task does not authorize a push to `main`.

## December manuscript audit

The current reference archive is the author's `Overleaf_December2026` export,
not earlier November or April drafts. It contains nine active main figures and
nine active supplementary figures. See `december_figure_reproduction.md` and
`december_figure_inventory.csv` for exact asset names and per-figure dependencies.
Archive/manuscript/image hashes are retained without copying the full manuscript
or its binary figure assets into the repository.

The follow-up search read code cells from 181 project source files, 464 other
notebook-directory source files, and five scratch/home source files, without
executing processing. These bounded scans found no further verified exact sources
for the outstanding panels. A separate local source/table search found the
257-row manually reviewed lag candidate described above.

## Further checks after the PR was opened

A content-based search of 663 notebook/script sources checked weather,
surface-event, origin-time and saved-amplitude terms. This located an additional
origin-time plotting variant in the server's
`RainierDas/Notebooks/Phase-picking/Phasepicking-plots.ipynb`, code cell 6. It uses
2-9 Hz, strain conversion and 0-10 seconds after the reference origin. Its first
panel reference is `2023-08-27 10:10:23`, whereas the December Figure 7 caption
says 10:10:24. The source timing was not changed or certified as the final v6
plot. The surface/weather final source versions remain unresolved.

The saved amplitude windows in
`/home/velgueta/notebooks/project_Mt-Rainier_DAS/Notebooks/` were inspected without
copying them into the repository. `pwave.npy` has shape (360, 4494) and
`swave.npy` has shape (260, 4494); these are older windows, not a verified copy of
the final 1.5-second phase-pick extraction. `noisetest.npy` has shape
(12000, 4494) and **zero finite samples**. Consequently it cannot recover the
missing noise RMS values. `variables_plot.npz` contains older geometry/SNR arrays,
not the required P/S/noise RMS table. These caches were not substituted for the
final table. The configured 200-Hz input for 27 August 2023 at 10:10 UTC remains
unlocated at the original path and aliases checked.
