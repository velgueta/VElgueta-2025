# Mount Rainier DAS

**Earthquake detection and seismic monitoring with telecommunication fiber**

Code and small data tables accompanying:

> Gaete-Elgueta, V. et al. *Distributed Acoustic Sensing on Telecommunication Fiber for Complementary, High-Resolution Seismic Monitoring at Mount Rainier.* Submitted to Seismica.

![Mount Rainier DAS study](banner.png)

## Start here

| I want to… | Start with |
| --- | --- |
| Reproduce a paper figure | [Figure notebooks](notebooks/README.md) |
| Download an event catalog | [Catalog guide](text-file/catalogs/README.md) |
| Use the final station-TM detections | [92-detection CSV](text-file/catalogs/TM_stations_92.csv) |
| Run the station template-matching workflow | [Five-station workflow](template-matching/stations_near_fiber/README.md) |
| Check what is reproducible and what is still missing | [Figure checklist](docs/figure_reproducibility_checklist.md) |
| Inspect inputs, settings and provenance | [Documentation index](docs/README.md) |

## Reproduce a result

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-figures.txt
python template-matching/stations_near_fiber/reproduce_catalog.py
jupyter lab
```

The command reconstructs the selected station catalog from its saved hit table;
no waveform downloads are needed. Choose a notebook from the [figure index](notebooks/README.md)
for plotting. See the [reproduction guide](docs/REPRODUCING_RESULTS.md) for
additional dependencies, external data and figure-specific requirements.

## Current station template-matching catalog

**92 automatic detections · 5 unique stations · median + 15 MAD**

The selected run uses **KAUT, LON, MILD, PARA and RER once each**, over
23 August–23 November 2023. Its CSV replaces the earlier repeated-MILD result;
the seven original-only detections were not appended manually.

[Download the catalog](text-file/catalogs/TM_stations_92.csv) ·
[Read the workflow](template-matching/stations_near_fiber/README.md) ·
[Inspect the completed-run record](docs/station_tm_five_unique_run.json)

TM timestamps are detection times; ML and ComCat tables contain origin times.
Catalog populations overlap and their totals must not be added. The
[dataset guide](text-file/README.md) records review status and timing details.

## Repository guide

```text
notebooks/          Figure entry points, association notebooks and retained analyses
text-file/          Small tables and data documentation
  catalogs/         Event catalogs and their index
  template_matching/ Saved station-TM hits for catalog reconstruction
  verification/     Station-waveform verification tables
  phase_picks/      Saved picks used in waveform examples
  recovered/        Candidate inputs with unresolved final selections
ML/                 Phase-picking and event-verification workflows
template-matching/  DAS workflows and the current five-station pipeline
cc/                 Cross-correlation and autocorrelation processing
bridge/             Bridge-resonance processing and plotting
scripts/            Table exports, panel assembly and catalog indexing
docs/               Figure instructions, provenance and historical audits
figures/            Generated outputs and retained review previews
```

The [notebook index](notebooks/README.md) separates current figure entry points
from retained exploratory and historical work. Existing analysis paths are
preserved so notebooks and scripts continue to find their inputs.

## Reproducibility status

The [checklist](docs/figure_reproducibility_checklist.md) accounts for all
**nine main and nine supplementary figures**. Some run from the included CSVs;
others require external waveforms, map inputs or final source identification.
The current catalog update does not regenerate manuscript figures. In
particular, the [Figure 8 station CC table](text-file/fig8_cc_stations.csv)
still represents the earlier repeated-MILD cache; see the [figure index](notebooks/README.md).

## Data, citation and license

Raw waveforms are distributed through the [Rainier DAS archive](https://dasway.ess.washington.edu/mora/index.html)
and are not included here. See the [data guide](text-file/README.md) for table
contents and the [reproduction guide](docs/REPRODUCING_RESULTS.md) for archive configuration.

Please cite the paper and the [repository archive on Zenodo](https://doi.org/10.5281/zenodo.15724911).
Code is provided under the [repository license](LICENSE).
