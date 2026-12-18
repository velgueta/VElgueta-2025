"""Reproduce the station catalog from saved MAD15 hits, without waveforms."""

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hits", type=Path,
        default=repo / "text-file/template_matching/station_TM_MAD15_hits.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=repo / "figures/station_TM_MAD15_reproduced.csv",
    )
    args = parser.parse_args()

    groups = {}
    with args.hits.open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["source_csv"]
            if Path(name).name != name or not name.endswith("_detections_MAD15.csv"):
                raise ValueError(f"Unexpected source filename: {name}")
            groups.setdefault(name, []).append(
                {"time_utc": row["time_utc"], "cc": row["cc"]}
            )
    if not groups:
        raise ValueError("The saved-hits table is empty.")

    with tempfile.TemporaryDirectory(prefix="rainier-station-tm-") as work:
        workdir = Path(work)
        for name, rows in groups.items():
            with (workdir / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["time_utc", "cc"])
                writer.writeheader()
                writer.writerows(rows)
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("merge_detections_6s.py"))],
            cwd=workdir, check=True,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            workdir / "station_TM_MAD15_deduplicated_6s.csv", args.output,
        )
    print(f"Reproduced catalog: {args.output.resolve()}")


if __name__ == "__main__":
    main()
