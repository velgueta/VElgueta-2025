"""Build or verify the small index of distributed event catalogs.

This utility reads saved results only. It never filters event rows, adjusts
timestamps or rewrites the scientific catalogs. Use --check for verification.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOGS = ROOT / 'text-file' / 'catalogs'
INDEX = CATALOGS / 'catalog_inventory.csv'
SPECS = [
    ('ComCat_regional_942.csv', 'ComCat', 'reference', 'regional_earthquakes',
     'time_utc', 'origin', 'Regional reference: 45-48 N, 123-120 W.'),
    ('PhaseNet_DAS_PyOcto_candidates_778.csv', 'PhaseNet-DAS', 'PyOcto',
     'automatic_candidates', 'time', 'origin', 'Candidates before visual review.'),
    ('PhaseNet_DAS_PyOcto_reviewed_514.csv', 'PhaseNet-DAS', 'PyOcto',
     'reviewed_linked_records', 'time', 'origin',
     'Reviewed historical-to-updated records; retain uncertainty flags.'),
    ('PyOcto_all_stations_1495.csv', 'ELEP stations', 'PyOcto',
     'automatic_associations', 'time', 'origin',
     'Full-network catalog; not equivalent to a fully visually reviewed catalog.'),
    ('PyOcto_five_stations_354.csv', 'ELEP stations', 'PyOcto',
     'automatic_associations', 'time', 'origin', 'KAUT, LON, MILD, PARA, RER.'),
    ('TM_DAS_85.csv', 'DAS template matching', 'not_applicable',
     'threshold_selected_detections', 'UTC', 'detection',
     'CC > 0.07; source includes artifacts excluded by the Figure S5 notebook.'),
    ('TM_stations_92.csv', 'Station template matching', 'not_applicable',
     'five_unique_station_automatic_detections', 'event_time_utc', 'detection',
     'KAUT, LON, MILD, PARA, RER once each; median + 15 MAD; no manual additions.'),
]


def inventory_text():
    rows = []
    report = json.loads((ROOT / 'docs/station_tm_five_unique_run.json').read_text())
    for name, method, association, selection, time_column, time_basis, notes in SPECS:
        path = CATALOGS / name
        data = path.read_bytes()
        if len(data) >= 5_000_000:
            raise ValueError(f'Catalog exceeds the small-table limit: {path}')
        reader = csv.DictReader(io.StringIO(data.decode('utf-8')))
        records = list(reader)
        if time_column not in (reader.fieldnames or []):
            raise ValueError(f'Missing time column {time_column}: {name}')
        if any(not row[time_column].strip() for row in records):
            raise ValueError(f'Empty timestamp in {name}')
        digest = hashlib.sha256(data).hexdigest()
        if name == 'TM_stations_92.csv':
            if digest != report['selected_catalog']['repository_sha256']:
                raise ValueError('Station catalog does not match the selected completed run.')
            if len(records) != report['automatic_detections']:
                raise ValueError('Station catalog count does not match the run record.')
        rows.append(dict(file=name, records=len(records), method=method,
                         association=association, selection=selection,
                         time_column=time_column, time_basis=time_basis,
                         sha256=digest, notes=notes))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='Verify the existing index without writing any files.')
    args = parser.parse_args()
    expected = inventory_text()
    if args.check:
        if not INDEX.is_file() or INDEX.read_text() != expected:
            raise SystemExit('Catalog inventory is missing or stale. Run this utility without --check to refresh it.')
        print('Verified 7 catalog counts, time columns and hashes; selected station-run hash matches.')
    else:
        INDEX.write_text(expected)
        print(f'Updated {INDEX.relative_to(ROOT)} (7 catalog entries).')


if __name__ == '__main__':
    main()
