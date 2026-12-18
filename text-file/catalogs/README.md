# Event catalogs

[Repository home](../../README.md) · [All data tables](../README.md) · [Figure S5 notebook](../../notebooks/FigS5_ML_TM_catalogs.ipynb)

Use the named CSV for the desired method. The counts below describe stored
records before figure-specific spatial filters, time corrections or artifact
exclusions. Catalogs overlap; counts are not additive.

| Catalog | Records | Contents |
| --- | ---: | --- |
| [ComCat regional](ComCat_regional_942.csv) | 942 | Earthquake reference for 45–48° N, 123–120° W. |
| [PhaseNet-DAS candidates](PhaseNet_DAS_PyOcto_candidates_778.csv) | 778 | Automatic PyOcto candidates before visual review. |
| [PhaseNet-DAS reviewed records](PhaseNet_DAS_PyOcto_reviewed_514.csv) | 514 | Records linked to the earlier visual review; uncertainty/review flags retained. |
| [Full-network ML](PyOcto_all_stations_1495.csv) | 1,495 | ELEP station picks associated with PyOcto. |
| [Five-station ML](PyOcto_five_stations_354.csv) | 354 | ELEP picks at KAUT, LON, MILD, PARA and RER, associated with PyOcto. |
| [DAS template matching](TM_DAS_85.csv) | 85 | Saved CC > 0.07 selection; includes 19 artifacts excluded in the S5 workflow. |
| **[Station template matching — selected result](TM_stations_92.csv)** | **92** | **Five unique stations, median + 15 MAD; no manual additions.** |

The [catalog inventory](catalog_inventory.csv) records counts, methods,
selection status, time columns and SHA256 hashes. It is a metadata index,
not an additional earthquake catalog. Refresh or verify it from the repository
root with `python scripts/catalog_inventory.py` or append `--check`.

## Selected station-TM CSV

`TM_stations_92.csv` is the complete automatic catalog from the completed
five-unique-station run. It includes the seven newly selected candidates and
does not append the seven confirmed original-only detections. The old weighting
and catalog remain in Git history at `7857d41`.

| Column | Meaning |
| --- | --- |
| `event_time_utc` | Saved detection timestamp in UTC. |
| `cc` | Network CC of the winning detection. |
| `template_id` | Identifier of the winning template. |
| `source_csv` | Per-template MAD15 hit table supplying the detection. |
| `time` | Retained copy of the saved detection timestamp. |

The [workflow guide](../../template-matching/stations_near_fiber/README.md)
explains processing and reconstruction from 2,111 saved hits. The
[completed-run record](../../docs/station_tm_five_unique_run.json) supplies the
source hash and validation. The automatic count is not a claim that all
92 records were newly visually confirmed; the seven new detections remain
classified as probable earthquakes.

## Time, selection and review conventions

- ML and ComCat tables contain origin times. TM tables contain detection times;
  these are not automatically interchangeable.
- Saved files preserve their timestamps. Figure S5 applies its own DAS clock
  correction, evaluation interval, spatial filters and artifact exclusions.
  Consult the notebook for those rules; downloading a CSV does not apply them.
- The PhaseNet-DAS reviewed population consists of linked records; retained
  uncertainty flags must be carried into any new interpretation.
- Station ML associations have not received the same visual review as the
  selected DAS records. A stored association count is not a confirmed-earthquake
  count.

The selected station CSV is current. Existing manuscript images and the Figure 8
station CC display table have not been regenerated from this new run.
