import os, glob, csv
import numpy as np
from obspy import UTCDateTime

ROOT_DIR = os.getcwd()
OUT_DIR = os.environ["RAINIER_STATION_TM_DETECTIONS_OUTPUT"]
os.makedirs(OUT_DIR, exist_ok=True)

K = 15

print("ROOT:", ROOT_DIR)
print("OUTPUT:", OUT_DIR)

def load_cc_folder(folder):

    files = sorted(glob.glob(os.path.join(folder, "cc_*.npy")))
    if not files:
        return None, None

    t_all = []
    cc_all = []

    for f in files:

        d = np.load(f, allow_pickle=True).item()

        t_block = UTCDateTime(d["t_block_start_utc"])
        t_rel = np.asarray(d["times_sec"], float)
        cc = np.asarray(d["cc_windows"], float)

        t_abs = np.array([(t_block + float(s)).datetime for s in t_rel], dtype=object)

        t_all.append(t_abs)
        cc_all.append(cc)

    t_all = np.concatenate(t_all)
    cc_all = np.concatenate(cc_all)

    order = np.argsort(t_all)

    return t_all[order], cc_all[order]


folders = [p for p in glob.glob("*") if os.path.isdir(p) and not p.startswith("detecciones")]

for folder in sorted(folders):

    t_all, cc_all = load_cc_folder(folder)

    if t_all is None:
        continue

    cc_clean = cc_all[np.isfinite(cc_all)]

    median = float(np.median(cc_clean))
    mad = float(np.median(np.abs(cc_clean - median)))

    thresh = median + K * mad

    hits = np.where(cc_all >= thresh)[0]

    out_csv = os.path.join(OUT_DIR, f"{folder}_detections_MAD15.csv")

    with open(out_csv, "w", newline="") as f:

        w = csv.writer(f)
        w.writerow(["time_utc", "cc"])

        for i in hits:
            w.writerow([str(t_all[i]), float(cc_all[i])])

    print(f"{folder}: hits={len(hits)}  median={median:.4f}  MAD={mad:.4f}  threshold={thresh:.4f}")

print("DONE")
