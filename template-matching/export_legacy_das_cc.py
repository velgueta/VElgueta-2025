#!/usr/bin/env python3
"""Export Figure 8 DAS CC samples after verifying every block's timestamp mapping.

The recovered driver enumerates existing minute files chronologically and saves
one corrs_<index>_.npy per successful block. This exporter reconstructs that exact
file ordering, then verifies every original timestamp against the saved joined
timestamp vector. Missing CC indices remain gaps. No waveform samples are read,
no correlations are recomputed, and no times are assigned from file position alone.

The source matching interval, Figure 8 threshold 0.07, and existing 30-minute
minimum/maximum plotting reduction are preserved.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import time

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py
import numpy as np
import pandas as pd

START = dt.datetime(2023, 8, 23, 21)
END = dt.datetime(2023, 11, 23, 21)
THRESHOLD = 0.07
BIN_US = 30 * 60 * 1_000_000
TEMPLATE_SAMPLES = 250  # Preserved 5-second template at 50 Hz
EXPECTED_CC_SAMPLES = 3000
FILE_RE = re.compile(r"rainier_50Hz_(\d{4}-\d{2}-\d{2})_(\d{2})\.(\d{2})\.00_UTC\.h5$")
CACHE_RE = re.compile(r"corrs_(\d+)_\.npy$")


def ordered_files(root):
    files = []
    first_day, last_day = START.timetuple().tm_yday, END.timetuple().tm_yday
    for day in sorted(root.iterdir()):
        if not day.name.isdigit() or not first_day <= int(day.name) <= last_day:
            continue
        if not day.is_dir():
            continue
        for path in day.iterdir():
            match = FILE_RE.fullmatch(path.name)
            if match:
                when = dt.datetime.strptime(match[1] + " " + match[2] + ":" + match[3], "%Y-%m-%d %H:%M")
                if START <= when < END:
                    files.append((when, path))
    return [path for _, path in sorted(files)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="Year directory containing Julian-day subdirectories")
    parser.add_argument("--cache", type=Path, required=True, help="Saved CC folder for the intended template")
    parser.add_argument("--timestamps", type=Path, required=True, help="Original joined timestamp HDF5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must name a CSV")
    files = ordered_files(args.raw_root)
    cache = {int(m[1]): p for p in args.cache.iterdir() if (m := CACHE_RE.fullmatch(p.name))}
    if not files or not cache or min(cache) < 0 or max(cache) >= len(files):
        raise ValueError("Cache indices do not fit the recovered driver's input-file ordering")
    extrema, keep = {}, {}
    offset = finite_count = hit_count = 0
    tail_samples = tail_blocks = 0
    timestamp_hash = hashlib.sha256()
    start_clock = time.monotonic()
    with h5py.File(args.timestamps, "r") as joined:
        joined_times = joined["timestamps"]
        for i, path in enumerate(files):
            with h5py.File(path, "r") as f:
                times = np.asarray(f["Acquisition/Raw[0]/RawDataTime"], dtype=np.int64)
                raw_samples = f["Acquisition/Raw[0]/RawData"].shape[0]
                if raw_samples != len(times):
                    raise ValueError(f"Raw data/time length mismatch at input index {i}")
            stop = offset + len(times)
            if stop > len(joined_times) or not np.array_equal(times, joined_times[offset:stop]):
                raise ValueError(f"Timestamp mapping failed at input index {i}: {path}")
            timestamp_hash.update(times.tobytes())
            offset = stop
            if i in cache:
                cc = np.asarray(np.load(cache[i], allow_pickle=False), dtype=float).reshape(-1)
                consumed = (raw_samples // TEMPLATE_SAMPLES) * TEMPLATE_SAMPLES
                if len(cc) != consumed or len(cc) != EXPECTED_CC_SAMPLES:
                    raise ValueError(f"CC length does not match original non-overlapping-window calculation at input index {i}")
                # The original window_and_correlate drops an incomplete final window.
                unused = len(times) - consumed
                tail_samples += unused
                tail_blocks += int(unused > 0)
                cc_times = times[:consumed]
                valid = np.isfinite(cc)
                finite_count += int(valid.sum())
                hits = np.flatnonzero(valid & (cc >= THRESHOLD))
                hit_count += len(hits)
                for j in hits:
                    keep[(i, int(j))] = (int(cc_times[j]), float(cc[j]))
                buckets = cc_times // BIN_US
                for bucket in np.unique(buckets[valid]):
                    indices = np.flatnonzero(valid & (buckets == bucket))
                    lo = int(indices[np.argmin(cc[indices])])
                    hi = int(indices[np.argmax(cc[indices])])
                    low, high = (i, lo, int(cc_times[lo]), float(cc[lo])), (i, hi, int(cc_times[hi]), float(cc[hi]))
                    if int(bucket) not in extrema:
                        extrema[int(bucket)] = [low, high]
                    else:
                        old = extrema[int(bucket)]
                        if (low[3], low[2]) < (old[0][3], old[0][2]):
                            old[0] = low
                        if (-high[3], high[2]) < (-old[1][3], old[1][2]):
                            old[1] = high
            if (i + 1) % 20000 == 0:
                print(f"Verified {i + 1}/{len(files)} input timestamp blocks", flush=True)
        if offset != len(joined_times):
            raise ValueError("Joined timestamp vector has unmatched trailing samples")
    for pair in extrema.values():
        for i, j, stamp, value in pair:
            keep[(i, j)] = (stamp, value)
    records = sorted((stamp, value, i, j) for (i, j), (stamp, value) in keep.items())
    out = pd.DataFrame({"time_utc": pd.to_datetime([r[0] for r in records], unit="us"),
                        "cc": [r[1] for r in records]})
    csv_text = out.to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%S.%f", float_format="%.5f")
    if len(csv_text.encode()) >= 5_000_000:
        raise ValueError("CSV exceeds the repository's 5 MB limit; no output was written")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(csv_text)
    info = {"raw_root": str(args.raw_root), "cache": str(args.cache), "timestamp_file": str(args.timestamps),
            "raw_input_files": len(files), "saved_cc_blocks": len(cache), "missing_cc_blocks": len(files) - len(cache),
            "first_raw_file": str(files[0]), "last_raw_file": str(files[-1]),
            "ordered_file_list_sha256": hashlib.sha256(("\n".join(map(str, files)) + "\n").encode()).hexdigest(),
            "all_timestamp_samples_verified": offset, "timestamp_vector_sha256": timestamp_hash.hexdigest(),
            "finite_cc_samples": finite_count, "above_threshold_samples_before_rounding": hit_count,
            "threshold": THRESHOLD, "original_window_samples": TEMPLATE_SAMPLES,
            "unprocessed_tail_samples": tail_samples, "blocks_with_unprocessed_tail": tail_blocks, "reduction": "30-minute minima/maxima plus all CC samples >= threshold",
            "rows": len(out), "output_bytes": args.output.stat().st_size,
            "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            "elapsed_seconds": time.monotonic() - start_clock,
            "waveform_samples_read": False, "original_sources_modified": False}
    args.output.with_suffix(".provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
