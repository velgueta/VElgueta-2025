# VElgueta-2025

Code, data tables and figures for the paper:

> Gaete-Elgueta, V. et al. *Distributed Acoustic Sensing on Telecommunication Fiber for Complementary, High-Resolution Seismic Monitoring at Mount Rainier.* Submitted to Seismica.

![Banner](banner.png)

## Structure

```text
text-file/          CSV and txt tables used by the figures (see text-file/README.md)
  catalogs/         three-month DAS, station, template-matching and ComCat catalogs
  verification/     check of the events on station waveforms
notebooks/          one notebook per figure, and broadband picking and association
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

Open a notebook from the table and choose **Run All**. Figures are written to `figures/`.

## Figures

**From CSV**: runs with the tables in this repository.
**Needs table**: the plotting code is here, but one table still has to be added.
**Needs waveforms**: draws DAS or seismometer data, which are in the data archive and not in this repository.

| Figure | Code | Status |
| --- | --- | --- |
| 1a Cable and stations | `notebooks/Locate_Cable_Paradise-Ashford.ipynb` (channel locations) | Map code not included |
| 1b Seismicity | `notebooks/Map_seisRainier.ipynb` | From CSV (downloads topography) |
| 2a, 2b Traffic, snowplow | | Needs waveforms, code not included |
| 2c Bridge resonance | `bridge/resonances-computing.py`, `bridge/Bridge_plot.ipynb` | Needs waveforms |
| 3 Earthquake types | `notebooks/plot-regionalandlocal-quakes-paper.ipynb` | Needs waveforms |
| 4 Surface event | | Needs waveforms, code not included |
| 5 Parameters along the cable | `notebooks/Fig5_S6_amplitudes_from_csv.ipynb` | Needs table `fig5_S6_channel_amplitudes.csv` |
| 6 Detectability | `notebooks/LDA-plots.ipynb` | From CSV |
| 7 ELEP picks | `notebooks/Phasepicking-plots.ipynb` | Needs waveforms |
| 8 Template matching | `template-matching/` | Needs table (CC in time) and plotting code |
| 9 Noise correlations | `cc/` | Needs waveforms, plotting code not included |
| S1 Time calibration | `notebooks/CC-DASchannels-seismometers.ipynb` | Needs waveforms |
| S2 Cable burial | | Diagram |
| S3 Lag over time | `notebooks/CC-DASchannels-seismometers.ipynb` | Needs table (lag per event) |
| S4 New event | | Needs waveforms, code not included |
| S5 DAS and stations, three months | `notebooks/FigS5_ML_TM_catalogs.ipynb` | From CSV |
| S6 RMS amplitudes | `notebooks/Fig5_S6_amplitudes_from_csv.ipynb` | Needs table `fig5_S6_channel_amplitudes.csv` |
| S7 Geological map | | Map from Fiske et al. (1964) |
| S8 Lidar | `notebooks/LIdar-map.ipynb` | Needs lidar file |
| S9 Surface event spectrogram | | Needs waveforms, code not included |

`fig5_S6_channel_amplitudes.csv` is written by `notebooks/plotroad_plusamplitudes_revision_review.ipynb`, which reads the waveforms.

## Data

Waveforms: https://dasway.ess.washington.edu/mora/index.html

## Citation

Please cite the paper above and this repository: https://doi.org/10.5281/zenodo.15724911
