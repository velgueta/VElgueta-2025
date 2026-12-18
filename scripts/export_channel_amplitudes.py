#!/usr/bin/env python3
"""Export the Figure 5/S6 channel table using the preserved notebook calculation.

Only input/output locations are configurable. Scientific settings are copied
from plotroad_plusamplitudes_revision_review.ipynb, cells 13,14,15,17,20.
The source uses 1.5-second raw-data windows and a 10-second pre-P noise offset;
its noise setting differs from the December text's 5 seconds and is preserved.
No waveform arrays are written. The HDF5 input is opened read-only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py
import numpy as np
import pandas as pd

CORE_SOURCE = r'''noise_off= 10
win      = 1.5
chan_max = 3190
T, C     = raw.shape
nwin     = int(round(win*fs))
off      = int(round(noise_off*fs))
t_abs    = pd.to_datetime(time_us.astype('int64'),unit='us',utc=True)
t0       = t_abs[0]
# Step: Apply strain correction
# =============================================================================
gl       = 9.571428805203961  # Gauge Length in meters
correction_factor = (1550 * 1e-9) / (0.78 * 4 * np.pi * 1.4682 * gl)
print("Correction factor:", correction_factor)


dfp['trace_p_arrival'] = pd.to_datetime(dfp['trace_p_arrival'], utc=True, errors='coerce')
dfp['trace_s_arrival'] = pd.to_datetime(dfp['trace_s_arrival'], utc=True, errors='coerce')
dfp['station_code']    = pd.to_numeric(dfp['station_code'], errors='coerce')

# outputs to save the data
pwin = np.full((C,nwin),np.nan)
swin = np.full((C,nwin),np.nan)
noisewin = np.full((C,nwin),np.nan)

# function to cut it
def put_window(dst, ch, start, length):
    """Copy raw[start:start+length, ch] into dst[ch, :], padding with NaN if clipped."""
    if ch < 0 or ch >= C:
        return
    s = int(start); e = int(start + length)
    if e <= 0 or s >= T:
        return
    sclip, eclip = max(0, s), min(T, e)
    seg = raw[sclip:eclip, ch].astype(float)
    out = np.full(length, np.nan)
    left = sclip - s
    out[left:left+seg.size] = seg
    dst[ch, :] = out

# --- Build windows from official picks (1 s each) ---
for _, r in dfp.iterrows():
    # channel (as a plain int)
    if pd.isna(r['station_code']):
        continue
    ch = int(r['station_code'])
    if not (0 <= ch < C):
        continue  # skip channels outside your sliced [0:3000)

    # ----- P window: [P, P + 1s)
    if pd.notna(r['trace_p_arrival']):
        p_idx = int(round((r['trace_p_arrival'] - t0).total_seconds() * fs))
        put_window(pwin, ch, p_idx, nwin)

        # noise: 1 s ending 5 s before P → [P - 5s - 1s, P - 5s)
        n_end = p_idx - off
        n_beg = n_end - nwin
        put_window(noisewin, ch, n_beg, nwin)

    # ----- S window: [S, S + 1s)
    if pd.notna(r['trace_s_arrival']):
        s_idx = int(round((r['trace_s_arrival'] - t0).total_seconds() * fs))
        put_window(swin, ch, s_idx, nwin)

print(f"fs = {fs:.2f} Hz | T={T}, C={C}, nwin={nwin} samples")
print("pwin:", pwin.shape, "swin:", swin.shape, "noisewin:", noisewin.shape)

pwin_raw = pwin.copy()
swin_raw = swin.copy()
noisewin_raw = noisewin.copy()


SL = slice(0, 3191)           # use channels 0–3190
R_floor_km = 0.5              # avoid 0 km
use_depth = True
pwin = pwin_raw * correction_factor
swin = swin_raw * correction_factor
noisewin = noisewin_raw * correction_factor
# Masks: a channel is valid if it has a window
valid_noise = np.isfinite(noisewin[SL]).any(axis=1)
valid_P = np.isfinite(pwin[SL]).any(axis=1)
valid_S = np.isfinite(swin[SL]).any(axis=1)
valid_all = valid_noise & valid_P & valid_S #
#RMS function that ignores NaNs
def rms_nan(x):
    return np.sqrt(np.nanmean(x**2)) if np.isfinite(x).any() else np.nan

rms_P = np.array([rms_nan(row) for row in pwin[SL]])
rms_S = np.array([rms_nan(row) for row in swin[SL]])
rms_N = np.array([rms_nan(row) for row in noisewin[SL]])

SNR_P = rms_P / rms_N
SNR_S = rms_S / rms_N # Keep only valid channels
idx = np.arange(3191) # x axis (0–3190)
idx_v = idx[valid_all]
rms_Pv = rms_P[valid_all]
rms_Sv = rms_S[valid_all]
rms_Nv = rms_N[valid_all]
SNR_Pv = SNR_P[valid_all]
SNR_Sv = SNR_S[valid_all]

use_depth = True              # use ev_depth_km if available
# ==========================

# -------- Helpers: hypocentral distance --------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

def compute_dist_km(chan_lat, chan_lon, ev_lat, ev_lon, ev_depth_km=0.0, chan_elev_km=None):
    chan_lat = np.asarray(chan_lat, float)
    chan_lon = np.asarray(chan_lon, float)
    epi = haversine_km(chan_lat, chan_lon, ev_lat, ev_lon)
    if chan_elev_km is not None:
        z = np.asarray(chan_elev_km, float)
        z = np.clip(ev_depth_km - z, 0.0, None)
    else:
        z = np.full_like(epi, float(ev_depth_km))
    return np.sqrt(epi**2 + z**2)

# --------- 1) Data selection (0–3190) ---------
idx = np.arange(pwin.shape[0])[SL]

def rms_nan(row):
    return np.sqrt(np.nanmean(row**2)) if np.isfinite(row).any() else np.nan

valid = np.isfinite(rms_P) & np.isfinite(rms_S) & np.isfinite(rms_N)

# --------- 2) Distance R (uses the best source available) ---------
C_sel = len(idx)

dist_km = None

# ========= EVENT INFO =========
ev_lat = 46.7722
ev_lon = -121.9588
ev_depth_km = 9.5   # depth in km

# ========= DISTANCE (0–3000 channels) =========
# Try to get lat/lon per channel
if ('df1' in globals() and "Latitude [°]" in df1.columns and "Longitude [°]" in df1.columns):
    chan_lat = df1["Latitude [°]"].to_numpy(dtype=float)[SL]
    chan_lon = df1["Longitude [°]"].to_numpy(dtype=float)[SL]

    # use depth-corrected distance
    dist_km = compute_dist_km(
        chan_lat, chan_lon,
        ev_lat, ev_lon,
        ev_depth_km,
        globals().get('chan_elev_km', None)
    )

# If you don't have lat/lon, fallback to fiber distance
elif 'optical_dist_m' in globals():
    dist_km = np.asarray(optical_dist_m, float)[SL] / 1000.0

elif 'dx_m' in globals():
    dist_km = (np.arange(pwin.shape[0], dtype=float)[SL] * float(dx_m)) / 1000.0

else:
    print("WARNING: No coords — using channel index as distance proxy (not physical)")
    dist_km = np.arange(len(rms_P), dtype=float) + 1

# Ensure no zeros
R_used = np.where(np.isfinite(dist_km) & (dist_km>0.5), dist_km, 0.5)'''


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Original 200-Hz HDF5 minute")
    parser.add_argument("--picks", type=Path, required=True, help="Original per-channel P/S pick CSV")
    parser.add_argument("--cable", type=Path, default=root / "text-file/Paradise2NisquallyEntrace_Channels_interp_direction.csv")
    parser.add_argument("--output", type=Path, required=True, help="Destination small CSV; never a waveform path")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must name a CSV file")
    if args.output.resolve() in {args.raw.resolve(), args.picks.resolve(), args.cable.resolve()}:
        parser.error("Output must differ from every input")
    with h5py.File(args.raw, "r") as f:
        raw = f["Acquisition/Raw[0]/RawData"][:, :]
        time_us = np.asarray(f["Acquisition/Raw[0]/RawDataTime"])
        attrs = dict(f["Acquisition"].attrs)
    fs = float(attrs["MaximumFrequency"]) * 2.0
    if fs != 200.0:
        raise ValueError(f"Expected the original 200-Hz input; found {fs:g} Hz")
    state = {"np": np, "pd": pd, "raw": raw, "time_us": time_us, "fs": fs,
             "dfp": pd.read_csv(args.picks), "df1": pd.read_csv(args.cable)}
    exec(compile(CORE_SOURCE, "preserved_amplitude_notebook_cells", "exec"), state)
    out = pd.DataFrame({"Channel": np.arange(len(state["rms_P"])),
                        "rms_P": state["rms_P"], "rms_S": state["rms_S"],
                        "rms_N": state["rms_N"], "R_km": state["R_used"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    if args.output.stat().st_size >= 5_000_000:
        raise ValueError("Export exceeds the repository's 5 MB CSV limit")
    info = {"raw_path": str(args.raw), "raw_bytes": args.raw.stat().st_size,
            "raw_shape": list(raw.shape), "sampling_rate_hz": fs,
            "first_sample_time_us": int(time_us[0]), "last_sample_time_us": int(time_us[-1]),
            "source_notebook": "notebooks/plotroad_plusamplitudes_revision_review.ipynb",
            "source_cells_zero_based": [13, 14, 15, 17, 20],
            "core_source_sha256": hashlib.sha256(CORE_SOURCE.encode()).hexdigest(),
            "picks_path": str(args.picks), "picks_sha256": hashlib.sha256(args.picks.read_bytes()).hexdigest(),
            "cable_path": str(args.cable), "cable_sha256": hashlib.sha256(args.cable.read_bytes()).hexdigest(),
            "window_seconds": state["win"], "noise_offset_seconds": state["noise_off"],
            "extraction_array": "raw phase, not the display-filtered array",
            "rows": len(out), "finite_counts": {k: int(np.isfinite(out[k]).sum()) for k in ["rms_P", "rms_S", "rms_N", "R_km"]},
            "output_bytes": args.output.stat().st_size,
            "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}
    args.output.with_suffix(".provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
