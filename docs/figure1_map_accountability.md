# Figure 1: panel sources and map accountability

The author confirmed that Figure 1 is assembled from separate panels and that
Figure 1b is her contribution, made with `Map_seisRainier.ipynb`. The shared
workflow involved Veronica and Manuelka. Figure 1a's individual author and the
exact assembly application/source have not been assigned here.

A manually assembled figure can be documented through its underlying panel
code, inputs and final artwork. A separate notebook that recreates the complete
page layout is not required to establish the map's computational provenance.

## Panel chain

| Component | Source | Accountability |
| --- | --- | --- |
| 1a cable geometry/orientation | `notebooks/Locate_Cable_Paradise-Ashford.ipynb` and its GPS/tap tables | Provides a computational cable layer; final imagery, labeling and panel ownership are not confirmed. |
| 1b seismicity map | `notebooks/Map_seisRainier.ipynb` | Author-confirmed Veronica contribution. Portable code follows the Mac authoring version and includes its original catalog, swarm and template layers. |
| Final Figure 1 | December Overleaf `Figures/seismicitymap_v4.pdf` | Author-confirmed panel assembly. Focus rectangle and final labels/formatting may belong to the assembly step rather than the base-map notebook. |

The referenced final-artwork hash is in `december_figure_inventory.csv`.

## Figure 1b input tables

| Input | Rows | Use |
| --- | ---: | --- |
| `text-file/pnsn_event_export_20240613.csv` | 487 | Main saved PNSN catalog export; longitude, latitude, magnitude and depth. |
| `text-file/fig1b_swarm_events.csv` | 47 | Original additional swarm plotting layer; copied from server `pnsn_event_export_5dias.csv`. |
| `text-file/fig1b_template_event.csv` | 1 | Original single example-template layer; copied from server `Template-location.csv`. This is not the 50-template detection catalog. |
| `text-file/MtRainier_seis.txt` | 48 | Network/station locations and deployment epochs. |
| `text-file/Paradise2NisquallyEntrace_Channels.csv` | 4,494 | Cable channels; 3,191 rows have finite geographic coordinates. |

The two small overlay inputs and their original plotting calls were absent from
the earlier portable copy. They have been restored from the author's Mac notebook
and the byte-identical original server tables. They are kept as separate layers,
as in that source. Across all three event layers there are 535 plotting rows and
488 distinct saved event IDs; 46 swarm IDs and the single template ID also appear
in the main catalog. Plotting-row totals must not be read as additional earthquakes.
No physical-event deduplication, catalog revision reconciliation or new selection
has been introduced.

The stored event files are historical snapshots. Their magnitude/location values
are retained, including the example-template magnitude 2.9. They have not been
replaced with revised ComCat values or the separate three-month S5 catalog.

## Exact settings and observed coverage

- Region: west/east/south/north `[-122.1, -121.45, 46.65, 47.0]` in the Mac
  authoring version and portable notebook; projection `M15c`.
- Relief: GMT Earth Relief `03s`; gradient azimuth 315 degrees; transparency 30.
- Depth color input: `Depth Km`; configured palette `roma.cpt`.
- Event symbol-size expression: `0.2 + 0.1 * Magnitude`.
- Main table's observed event times: 25 August 2023 06:01:39 UTC to
  11 June 2024 04:05:45 UTC. These are observed first/last records, not proof of
  the original requested query boundaries. The figure caption describes
  23 August 2023 to 13 June 2024.
- The notebook does not apply a date, magnitude, depth or active-station filter.
  The viewport contains 469 main-catalog event centers and 40 station centers.

The station inventory has 48 distinct network/station entries. An independent
epoch audit against the caption's map period finds 33 overlapping deployments
and 15 outside that period. The notebook passes all 48 entries to GMT; the
13-station short list defined in another cell is not used by the plotting call.
The audit does not silently convert this into a 33-station map.

The original magnitude-legend diameters are 0.4/0.5/0.6 for M1/M2/M3, while the
size expression gives 0.3/0.4/0.5. Both are retained for author review. No symbol
scale has been adjusted during this accountability update.

## Version distinction

The Mac source is `/Users/veronicaage/Downloads/Map_seisRainier.ipynb`.
The server also has
`/home/velgueta/notebooks/project_Mt-Rainier_DAS/Notebooks/Map_seisRainier.ipynb`.
That server snapshot uses an eastern bound of -121.5 and contains an additional
map variant. It was not substituted for the Mac version's -121.45 bound. This
distinction is recorded rather than silently harmonized with the assembled art.

## Reproduce the accountability audit

```bash
python scripts/audit_figure1_map_inputs.py --output docs/figure1_map_inputs.json
```

This standard-library audit records hashes, actual input coverage, overlap of
saved IDs, the region read directly from the notebook, and the station-epoch
check. It neither queries a new earthquake catalog nor changes map selections.

To render the panel, install native GMT with PyGMT as described in the repository
requirements, then run `notebooks/Map_seisRainier.ipynb`. It writes
`figures/seismicitymap.pdf`; GMT may download/cache the relief grid. The present
accountability check validated source and inputs, not a new GMT render: this
local environment has the Python package but lacks the native GMT shared library.
Final cropping, labels and combination with panel 1a remain an assembly step.
