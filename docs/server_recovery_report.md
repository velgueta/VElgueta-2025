# Server figure-source recovery

Date: 17 December 2026. Branch: `figures-csv-docs`.
Pull request base commit: `89a995d78a3799b48f83278a72b60eccc670d2c1`.

## Current status after checking the current archive mount

The old `p-jbod1` path was obsolete; the actual 200-Hz input is accessible at
`/1-fnp/petasaur/jbod1/rainier/2023/08/27/decimator_2023-08-27_10.10.00_UTC.h5`.
The following earlier blockers are now resolved:

- Figures 5/S6: the 3,191-row RMS table has been regenerated with unchanged
  source calculations; its notebook and the assembled S6 PDF were tested.
- Figure 8: both CSVs are present and the full notebook executes. Every one of
  387,097,413 timestamps was checked against the saved joined vector.
- Figures 3/7: origin-time/strain plotting variants and four original pick CSVs
  recovered; both notebooks executed successfully against external server inputs.
- S8: 17 GeoTIFFs located on the Mac; its configured original cable CSV is
  byte-identical to the repository table. Paths made configurable and a stray
  standalone `r` removed. Scientific settings preserved; computation not rerun.

No raw waveform, NumPy waveform array or GeoTIFF was copied into the repository.
The source 10-second noise offset and Figure 7 reference/caption difference
remain explicit; numerical parameters were not changed to match manuscript text.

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

## Recovery status and unresolved versions

### Figures 5/S6: recovered channel-amplitude table

`text-file/fig5_S6_channel_amplitudes.csv` is now present: 3,191 rows, 276,287
bytes. It was calculated from the located original 200-Hz minute and original
pick CSV using the preserved notebook cells. Finite P/S/noise counts are
3,005/3,013/3,005. See `channel_amplitudes_recovery.json` and
`scripts/export_channel_amplitudes.py`. The older missing-noise CSV/windows were
not used. The source uses raw phase arrays, a 1.5-second window, and a 10-second
noise offset; these settings are preserved despite the text's 5-second offset.

### Figure 8: recovered DAS table and verified mapping

`text-file/fig8_cc_DAS.csv` is now present: 8,536 rows, 303,009 bytes. The current
file list has 129,049 minute files and 125,811 saved CC blocks. All 387,097,413
raw timestamp entries were checked for equality with the original joined vector.
The original 250-sample window algorithm consumes 3,000 samples per successful
block. Twenty unused final samples in 18 slightly longer blocks explain the
initial length mismatch; those samples have no computed CC value and are not
assigned one. Missing CC blocks remain gaps. No times or CC values were invented.

The export took about 245 seconds, used a 25-minute hard limit, and did not read
waveform samples or recompute correlations. It retains the source's 0.07 plotting
threshold and existing 30-minute extrema reduction. The full Figure 8 notebook
executes with 94 DAS and 58 station threshold samples after excluding each
template maximum. These are single-template CC samples, not earthquake counts.

The new exporter avoids the legacy helper's unsorted concatenation/prefix
assumption; that original helper remains preserved as recovered. Exact input and
output hashes and unused-tail counts are in `das_cc_recovery.json`.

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
| 9 noise correlations | Rainier correlation processing is already in `cc/`. NoiseDas plotting examples were located, but `src/plot_moveout.py` points to a Melbourne example and uses 1-10 Hz; it was not relabeled as the Rainier 0.5-10 Hz panel. The underlying plotted panel sources and derived inputs were not verified; final assembly can be manual and does not require a combined notebook. |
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
existing CSV plotting functions unchanged. Those dependencies have now been recovered and tested, as described above.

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
final table. That initial search used obsolete mount names. The current `jbod1` mount has
since been verified and used successfully, as described above.

The expanded search also checked backups, notebook checkpoints and scoped
read-only IPython history entries for the pending figure names. No verified
final traffic/snowplow, surface-event/spectrogram or noise/weather composite
source was found in those checks. A preliminary match on `1465` in a surface
notebook was a filename substring, not proof of the S9 channel selection; it
was not published as the final S9 code.

A final targeted server check followed the exact relative CSV name recorded in
IPython history: `all-quakes-3months-nofilter-034_visualcorrected.csv`. Five
additional lag-result files in `RainierDas/Notebooks/` were inspected. One uses
`average_lag_time` rather than `median_lag`; the two statistics were not renamed
or substituted. Rendered candidate point patterns do not establish a match to
the December S3 image. No candidate has been silently installed as the final
S3 input, and no filter/value has been chosen to force a match.

Other source/caption details retained for author review: the recovered TM source
interval ends on 23 November at 21:00 UTC, while the Figure 8 caption says
22 November. The amplitude calculation uses source coordinates 46.7722,
-121.9588 and depth 9.5 km; the Figure 3 local-event caption gives different
epicentral coordinates. These original settings were not changed.

## Author clarification: panel assembly and Figure 1b

Figure 1 is author-confirmed as manually assembled, with panel 1b made by
Veronica using Map_seisRainier. Related collaborative figures should be tracked
by panel sources/inputs and final assembly; absence of a single combined
notebook is not sufficient to declare the science code missing. Exact ownership
of Figure 2 and the ambiguous final-two-figure reference is left unassigned.

The Mac authoring map contains two input/plot layers omitted from the earlier
portable copy. Their original 47-row swarm and one-row template CSVs were
recovered from the server and their plotting calls restored with the original
region/settings. A deterministic input audit and detailed accountability note
record all hashes, catalog coverage, station epochs, alternate server-map region,
and assembly steps without filtering or updating the original observations.

## Follow-up: station template matching near the fiber

Recovered `main_template_matching_algorithm_seis.py` and its two correlation
modules from `/home/velgueta/notebooks/RainierDas/TM-seismometerdata/`. The active
list is KAUT, LON, MILD, PARA, MILD, RER: five distinct stations and six columns.
The repeated MILD and the source station spelling are preserved. Active-column
counts and network averaging therefore must not be described as operating only
on distinct stations.

The same three-month output directory contains `run_detection_MAD15.py` and
`detecciones_MAD_15/merge_detections_6s_keepmax.py`. Its final 92-row CSV is
byte-identical to `text-file/catalogs/TM_stations_92.csv`. Restoring its 2,154
saved hits and running the recovered merger reproduces all 92 event selections;
one CC text value differs by approximately 1e-16 with local pandas serialization.
The existing paper catalog remains unchanged. The recovered scripts and compact
reproduction utility are in `template-matching/stations_near_fiber/`; source
hashes, transformations and validation are recorded in
`station_template_matching_recovery.json`. No original files were modified and
no waveform downloads or correlations were run.

### Upstream source check after author clarification

The five-entry station lists recovered from IPython history are waveform-review
cells reading the existing detection catalog; they do not generate the complete
correlation cache. A bounded upstream test ran original source functions on one
template and three hours. The six-column configuration matches the corresponding
saved CC segment across 2,136 interior windows (maximum difference about 1.22e-7);
the five-unique version differs by up to about 0.03022. The full three-month
92-event regeneration remains unexecuted. Metrics and limitations are recorded
in `station_tm_upstream_validation.json`; no source or paper catalog was changed.
