# Data and figure utilities

[Repository home](../README.md) · [Data guide](../text-file/README.md)

Run utilities from the repository root and inspect their configuration before
starting workflows that need external data.

| Utility | Purpose | Inputs |
| --- | --- | --- |
| [catalog_inventory.py](catalog_inventory.py) | Refresh or check the event-catalog index, row counts and hashes. | Included CSVs and the current station-run record; standard library only. |
| [export_channel_amplitudes.py](export_channel_amplitudes.py) | Recreate the amplitude table for Figures 5/S6 using the preserved source calculation. | External waveforms and picks. |
| [compose_figure_s6.py](compose_figure_s6.py) | Assemble the supplementary amplitude panels into one PDF. | Generated panels; see the amplitude notebook. |
| [audit_figure1_map_inputs.py](audit_figure1_map_inputs.py) | Inspect/account for Figure 1 map inputs. | Map input tables; inspect script arguments and the map accountability document. |

For the station event catalog, use the separate lightweight command:

```bash
python template-matching/stations_near_fiber/reproduce_catalog.py
```

The [station workflow guide](../template-matching/stations_near_fiber/README.md)
separates saved-hit reconstruction from a full external-data processing run.
