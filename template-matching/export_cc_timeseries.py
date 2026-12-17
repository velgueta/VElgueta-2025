#!/usr/bin/env python
"""Write the small CC table used by notebooks/Fig8_template_matching_from_csv.ipynb.

Reads the cc_*.npy files of ONE template and keeps the minimum and maximum CC of
every 30 minutes plus all windows at or above the threshold.

Example (the station folder of the 27 August 2023 template):
  python export_cc_timeseries.py /path/to/20230827T101023 0.55 ../text-file/fig8_cc_stations.csv

Each cc_*.npy file is a dictionary with t_block_start_utc, times_sec and cc_windows.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd


def load_cc(folder):
    times, values = [], []
    for f in sorted(glob.glob(os.path.join(folder, "cc_*.npy"))):
        d = np.load(f, allow_pickle=True).item()
        t0 = pd.Timestamp(str(d["t_block_start_utc"]))
        t0 = t0.tz_localize(None) if t0.tzinfo is None else t0.tz_convert("UTC").tz_localize(None)
        times.append(t0 + pd.to_timedelta(np.asarray(d["times_sec"], float), unit="s"))
        values.append(np.asarray(d["cc_windows"], float))
    if not times:
        raise SystemExit(f"No cc_*.npy files in {folder}")
    cc = pd.Series(np.concatenate(values), index=np.concatenate([t.values for t in times]))
    return cc[np.isfinite(cc)].sort_index()


def reduce_cc(cc, threshold, step="30min"):
    cc = cc.reset_index()
    cc.columns = ["time_utc", "cc"]
    groups = cc.groupby(cc["time_utc"].dt.floor(step))["cc"]
    keep = set(groups.idxmin()) | set(groups.idxmax()) | set(cc.index[cc["cc"] >= threshold])
    return cc.loc[sorted(keep)]


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    folder, threshold, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    series = load_cc(folder)
    small = reduce_cc(series, threshold)
    small.to_csv(out, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f", float_format="%.5f")
    print(f"{len(series)} windows read, {len(small)} written to {out}; "
          f"{int((small['cc'] >= threshold).sum())} at or above {threshold}")
