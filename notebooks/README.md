# Figure notebooks

[Repository home](../README.md) · [Installation and reproduction](../docs/REPRODUCING_RESULTS.md) · [Full figure checklist](../docs/figure_reproducibility_checklist.md)

Choose the designated entry point below. Additional notebooks are retained
for processing, source provenance or exploratory analysis; they are not all
intended to run sequentially. Figures are written to `figures/` where configured
by their source. Some panels were assembled manually.

## Main figures

| Figure | Subject | Entry point | Inputs / status |
| --- | --- | --- | --- |
| 1a | Cable orientation | [Cable map](Locate_Cable_Paradise-Ashford.ipynb) | Tables included; final background and annotations need accounting. |
| 1b | Stations and seismicity | [Seismicity map](Map_seisRainier.ipynb) | Inputs documented; GMT/topography required. |
| 2 | Traffic, snowplow and bridge | [Bridge processing](../bridge/resonances-computing.py), [bridge plotting](../bridge/Bridge_plot.ipynb) for panel c | External waveforms; final a/b sources remain to identify. |
| 3 | Earthquake examples | [Earthquake waveforms](plot-regionalandlocal-quakes-paper.ipynb) | Executed with external waveforms. |
| 4 | Surface event | See [checklist](../docs/figure_reproducibility_checklist.md) | Final plotting source remains to identify. |
| 5 | Cable parameters and amplitudes | [Amplitude figure](Fig5_S6_amplitudes_from_csv.ipynb) | Executed from included CSVs; noise-offset difference documented. |
| 6 | Detectability | [LDA figure](LDA-plots.ipynb) | Executed from included CSV. |
| 7 | ELEP phase picks | [Phase-pick examples](Fig7_ELEP_phase_picks.ipynb) | Picks included; executed with external waveforms. |
| 8 | Template matching | [Two-panel CC figure](Fig8_template_matching_from_csv.ipynb) | Executed from included CC tables; station CC is from the earlier cache. |
| 9 | Noise correlations | [CCF](../cc/calc_ccf.py), [ACF](../cc/calc_acf.py) processing | Final plotted inputs, weather data and panel sources remain to identify. |

## Supplementary figures

| Figure | Subject | Entry point | Inputs / status |
| --- | --- | --- | --- |
| S1 | Time calibration | [DAS/station correlation](CC-DASchannels-seismometers.ipynb) | External waveforms; final execution pending. |
| S2 | Cable burial | External drawing | Asset/source access recorded in the checklist. |
| S3 | Lag over time | [Lag plotter](FigS3_lag_from_csv.ipynb) | Candidate tables included; final selection unresolved. |
| S4 | Additional earthquake | [Waveform example](../template-matching/plot_new_event_S4.py) | External waveforms; final execution pending. |
| S5 | DAS and station methods | [Catalog comparison](FigS5_ML_TM_catalogs.ipynb) | Catalogs included; prior execution predates the station-TM CSV update. |
| S6 | Amplitudes, slope and lithology | [Amplitude panels](Fig5_S6_amplitudes_from_csv.ipynb), [PDF assembly](../scripts/compose_figure_s6.py) | Executed from included CSVs, including panel assembly. |
| S7 | Geological map | Cited external map | Source/access recorded in the checklist. |
| S8 | Lidar map | [Lidar notebook](LIdar-map.ipynb) | External tiles located; execution pending. |
| S9 | Surface-event spectrogram | See [checklist](../docs/figure_reproducibility_checklist.md) | Final source/input selection remains to identify. |

## Current catalog versus saved figures

The selected [station-TM CSV](../text-file/catalogs/TM_stations_92.csv) has
92 detections from KAUT, LON, MILD, PARA and RER once each. The old seven
original-only earthquakes are not appended. Figure S5 reads this canonical
path; rerunning it retains its existing dates, tolerances and exclusions.

Figure 8 reads compact correlation display tables rather than that event CSV.
Its station table still represents the earlier repeated-MILD cache. Replacing
the event catalog does not update this correlation series or regenerate either
figure. See the [completed-run record](../docs/station_tm_five_unique_run.json).

## Processing and retained analyses

- [Picking and association notebooks](broadband_picking_association/) contain
  the DAS and station association workflows and their input tables.
- [Machine-learning guide](../ML/README.md) describes waveform picking,
  candidate selection and station-waveform checks as distinct workflows.
- [Station template matching](../template-matching/stations_near_fiber/README.md)
  is the current five-station driver and catalog reconstruction workflow.
- [Recovered source notebooks](server_sources/README.md) preserve panel source
  evidence; they are not additional default figure entry points.
- [Revision index](REVISION_INDEX.md), [LDA notes](LDA_REVIEW.md) and the
  [code/version guide](../docs/current_figure_code.md) explain retained working
  versions such as `Phasepicking-plots.ipynb`, `plotroad_plusamplitudes.ipynb`,
  `plotroad_plusamplitudes_revision_review.ipynb` and
  `visibilityofseismicity_reviewer_100km.ipynb`.
