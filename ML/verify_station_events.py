#!/usr/bin/env python
"""
Verify that 5-station catalog events are real earthquakes and not random pick
associations, using public waveforms from EarthScope (IRIS) FDSN.

For each event:
  * download vertical-component data for KAUT, LON, MILD, PARA, RER
  * predict P and S arrivals from the catalog hypocentre (homogeneous Vp/Vs model)
  * measure SNR (2-15 Hz RMS, signal window / pre-P noise window)
  * count stations with SNR >= threshold at the predicted P or S
The same measurement is repeated at random "null" times (no catalog event nearby)
to estimate how often noise alone passes the test (false-positive rate).

Usage
-----
  pip install obspy pandas matplotlib
  python verify_station_events.py PyOcto_five_stations_corroboration.csv --out results
  # only the suspicious ones, with record-section plots:
  python verify_station_events.py PyOcto_five_stations_corroboration.csv \
         --classes Uncorroborated "Full network only" --plots

The input CSV needs: time, latitude, longitude, depth (km). Extra columns
(e.g. 'class' from the corroboration step) are carried through.
"""
import argparse, os, random
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth

STATIONS = ["KAUT", "LON", "MILD", "PARA", "RER"]
CHANS = "HHZ,BHZ,EHZ,SHZ,HNZ,ENZ"   # verticals; traces < MIN_SR sps are dropped
MIN_SR = 2.5 * 15.0
NETS = "*"
from obspy.taup import TauPyModel
TAUP = TauPyModel("iasp91")
VP, VS = 5.5, 3.2            # km/s, simple shallow-crust values near Rainier
FMIN, FMAX = 2.0, 15.0       # Hz
PRE, POST = 20.0, 40.0       # s of data around origin


def get_inventory(client, t0):
    inv = client.get_stations(network=NETS, station=",".join(STATIONS),
                              location="*", channel=CHANS, level="channel",
                              starttime=t0, endtime=t0 + 86400 * 120,
                              latitude=46.85, longitude=-121.76, maxradius=0.7)
    coords = {}
    for net in inv:
        for sta in net:
            coords.setdefault(sta.code, (sta.latitude, sta.longitude, sta.elevation / 1000.0, net.code))
    for code in sorted(set(STATIONS) - set(coords)):   # diagnose what exists under that name
        try:
            alt = client.get_stations(network=NETS, station=code, level="channel")
            print(f"  {code}: exists but not as a {CHANS} channel in this period/area:")
            for net in alt:
                for sta in net:
                    chans = sorted({c.code for c in sta})
                    print(f"    {net.code}.{sta.code} lat={sta.latitude:.3f} lon={sta.longitude:.3f} "
                          f"{sta.start_date.date} -> {sta.end_date.date if sta.end_date else 'open'} chans={chans}")
        except Exception:
            print(f"  {code}: not found in {client.base_url} under any network")
    return coords


def ttime(epi, dep, selev, phase):
    """Homogeneous model close in (< 40 km), iasp91 farther out."""
    hyp = np.hypot(epi, max(dep, 0) + selev)
    if epi < 40:
        return hyp / (VP if phase == "P" else VS)
    arr = TAUP.get_travel_times(source_depth_in_km=max(dep, 0.1), distance_in_degree=epi / 111.19,
                                phase_list=["p", "P", "Pn"] if phase == "P" else ["s", "S", "Sn"])
    return min(a.time for a in arr) if arr else hyp / (VP if phase == "P" else VS)


def rms(x):
    return float(np.sqrt(np.mean(x.astype(float) ** 2))) if len(x) else np.nan


def measure(client, origin, lat, lon, dep, coords, snr_min):
    """Return dict station -> (snr_p, snr_s) for one origin time."""
    t0 = UTCDateTime(origin)
    try:
        st = client.get_waveforms(NETS, ",".join(STATIONS), "*", CHANS,
                                  t0 - PRE, t0 + POST)
    except Exception:  # no data
        return {}
    for tr in list(st):
        if tr.stats.sampling_rate < MIN_SR:
            st.remove(tr)
    st.merge(fill_value=0)
    out = {}
    for sta, (slat, slon, selev, _net) in coords.items():
        tr = st.select(station=sta)
        if not tr:
            continue
        tr = sorted(tr, key=lambda t: t.stats.channel[0] != "H")[0].copy()  # prefer HHZ
        tr.detrend("demean"); tr.taper(0.05)
        tr.filter("bandpass", freqmin=FMIN, freqmax=FMAX, corners=4, zerophase=True)
        epi = gps2dist_azimuth(lat, lon, slat, slon)[0] / 1000.0
        tp, ts = t0 + ttime(epi, dep, selev, "P"), t0 + ttime(epi, dep, selev, "S")
        sr = tr.stats.sampling_rate

        def win(a, b):
            i0 = int((a - tr.stats.starttime) * sr); i1 = int((b - tr.stats.starttime) * sr)
            return tr.data[max(i0, 0):max(i1, 0)]

        noise = rms(win(tp - 14.0, tp - 3.0))
        snr_p = rms(win(tp - 1.5, tp + 3.0)) / noise if noise else np.nan
        snr_s = rms(win(ts - 1.5, ts + 4.0)) / noise if noise else np.nan
        out[sta] = (snr_p, snr_s, epi)
    return out


def best(v):
    vals = [x for x in v[:2] if np.isfinite(x)]
    return max(vals) if vals else np.nan


def measure_window(client, origin, lat, lon, dep, coords, snr_min):
    """Location-free test: strongest 1.5-s RMS in [t0-3, t0+15] s over pre-event noise [t0-17, t0-6] s.
    Use when catalog locations are poorly constrained (e.g. DAS-only events)."""
    t0 = UTCDateTime(origin)
    try:
        st = client.get_waveforms(NETS, ",".join(STATIONS), "*", CHANS, t0 - PRE, t0 + POST)
    except Exception:
        return {}
    for tr in list(st):
        if tr.stats.sampling_rate < MIN_SR:
            st.remove(tr)
    st.merge(fill_value=0)
    out = {}
    for sta in coords:
        tr = st.select(station=sta)
        if not tr:
            continue
        tr = sorted(tr, key=lambda t: t.stats.channel[0] != "H")[0].copy()
        tr.detrend("demean"); tr.taper(0.05)
        tr.filter("bandpass", freqmin=FMIN, freqmax=FMAX, corners=4, zerophase=True)
        sr = tr.stats.sampling_rate
        x = tr.data.astype(float); t = tr.times() + (tr.stats.starttime - t0)
        noise = rms(x[(t >= -17) & (t < -6)])
        sig = x[(t >= -3) & (t < 15)]
        n = max(int(1.5 * sr), 1)
        if not noise or len(sig) < n:
            continue
        run = np.sqrt(np.convolve(sig ** 2, np.ones(n) / n, mode="valid"))
        out[sta] = (float(run.max() / noise), np.nan, 0.0)
    return out


def summarize(meas, thr):
    """thr: dict station -> SNR threshold (or a float for all stations)."""
    det = [s for s, v in meas.items()
           if np.isfinite(best(v)) and best(v) >= (thr.get(s, np.inf) if isinstance(thr, dict) else thr)]
    return len(meas), len(det), ";".join(det)


def plot_section(client, row, coords, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = UTCDateTime(row["time"])
    try:
        st = client.get_waveforms(NETS, ",".join(STATIONS), "*", CHANS, t0 - PRE, t0 + POST)
    except Exception:
        return
    for tr in list(st):
        if tr.stats.sampling_rate < MIN_SR:
            st.remove(tr)
    if not st:
        return
    st.merge(fill_value=0); st.detrend("demean"); st.taper(0.05)
    st.filter("bandpass", freqmin=FMIN, freqmax=FMAX, zerophase=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, sta in enumerate(sorted(coords, key=lambda s: gps2dist_azimuth(row.latitude, row.longitude, *coords[s][:2])[0])):
        tr = st.select(station=sta)
        if not tr:
            continue
        tr = sorted(tr, key=lambda t: t.stats.channel[0] != "H")[0]
        t = tr.times() + (tr.stats.starttime - t0)
        ax.plot(t, k + 0.45 * tr.data / (np.abs(tr.data).max() or 1), lw=0.5, color="k")
        epi = gps2dist_azimuth(row.latitude, row.longitude, *coords[sta][:2])[0] / 1000
        ax.plot([ttime(epi, row.depth, coords[sta][2], "P")] * 2, [k - .4, k + .4], color="#257de0", lw=1.5)
        ax.plot([ttime(epi, row.depth, coords[sta][2], "S")] * 2, [k - .4, k + .4], color="#f47230", lw=1.5)
        ax.text(-PRE - 1, k, f"{sta} {epi:.0f} km", va="center", ha="right", fontsize=8)
    ax.set(xlim=(-PRE, POST), xlabel="Time from catalog origin (s)", yticks=[],
           title=f"{row['time']}  class={row.get('class', '')}  (blue=P, orange=S predicted)")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog")
    ap.add_argument("--out", default="station_verification")
    ap.add_argument("--snr", type=float, default=3.0)
    ap.add_argument("--min-stations", type=int, default=2)
    ap.add_argument("--classes", nargs="*", help="only these values of the 'class' column")
    ap.add_argument("--n-null", type=int, default=150, help="random noise times for false-positive rate")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--client", default="EARTHSCOPE")
    ap.add_argument("--stations", help="comma list, e.g. 2301,2302,... (default: KAUT,LON,MILD,PARA,RER)")
    ap.add_argument("--network", default="*")
    ap.add_argument("--mode", choices=["predicted", "window"], default="predicted",
                    help="predicted: windows at predicted P/S from catalog location; "
                         "window: location-free strongest-signal test (for poorly located events)")
    ap.add_argument("--local", action="store_true", help="only rows with within_25km == True")
    ap.add_argument("--channels", help="e.g. GPZ for ZE nodes (default: HHZ,BHZ,EHZ,SHZ,HNZ,ENZ)")
    a = ap.parse_args()
    global STATIONS, NETS, CHANS
    if a.stations:
        STATIONS = [x.strip() for x in a.stations.split(",")]
    NETS = a.network
    if a.channels:
        CHANS = a.channels

    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.catalog)
    df["depth"] = df["depth"] if "depth" in df else df["depth_km"]
    MEASURE = measure_window if a.mode == "window" else measure
    if a.local and "within_25km" in df:
        df = df[df["within_25km"].astype(str) == "True"].reset_index(drop=True)
    if a.classes and "class" in df:
        df = df[df["class"].isin(a.classes)].reset_index(drop=True)
    try:
        client = Client(a.client)
    except Exception:
        client = Client("IRIS")
    coords = get_inventory(client, UTCDateTime(df["time"].min()) - 86400)
    print("Stations found:", {k: v[3] for k, v in coords.items()})
    missing = set(STATIONS) - set(coords)
    if missing:
        print("WARNING: not found:", missing)

    # 1) Null test first: random times >= 120 s from every catalog event (full input catalog)
    times = np.array([UTCDateTime(t).timestamp for t in pd.read_csv(a.catalog)["time"]])
    null_meas, rng = [], random.Random(0)
    print(f"Null test: {a.n_null} random noise windows ...")
    while len(null_meas) < a.n_null:
        t = rng.uniform(times.min(), times.max())
        if np.min(np.abs(times - t)) < 120:
            continue
        r = df.sample(1, random_state=len(null_meas)).iloc[0]
        m = MEASURE(client, UTCDateTime(t), r.latitude, r.longitude, r.depth, coords, a.snr)
        if m:
            null_meas.append(m)
    # per-station threshold = max(--snr, 99th percentile of noise-only SNR)
    thr = {}
    for sta in coords:
        v = np.array([best(m[sta]) for m in null_meas if sta in m])
        v = v[np.isfinite(v)]
        thr[sta] = max(a.snr, float(np.percentile(v, 99))) if len(v) >= 20 else np.inf
    print("Per-station SNR thresholds:", {k: round(v, 2) for k, v in thr.items()})
    null_det = np.array([summarize(m, thr)[1] for m in null_meas])
    pd.DataFrame({"null_stations_detected": null_det,
                  **{f"snr_{s}": [round(best(m[s]), 2) if s in m else np.nan for m in null_meas] for s in coords}}
                 ).to_csv(os.path.join(a.out, "null_test.csv"), index=False)

    # 2) Events
    rows = []
    for i, r in df.iterrows():
        m = MEASURE(client, r["time"], r.latitude, r.longitude, r.depth, coords, a.snr)
        n_avail, n_det, which = summarize(m, thr)
        verdict = ("no data" if n_avail == 0 else
                   "real" if n_det >= a.min_stations else
                   "weak" if n_det == 1 else "noise-like")
        rows.append({**r.to_dict(), "stations_with_data": n_avail, "stations_detected": n_det,
                     "detected_at": which, "verdict": verdict,
                     **{f"snr_{s}": round(best(v), 2) for s, v in m.items()}})
        print(f"[{i+1}/{len(df)}] {r['time']}  {n_det}/{n_avail}  {verdict}")
        if a.plots:
            plot_section(client, r, coords, os.path.join(a.out, f"event_{i:04d}.png"))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "event_verification.csv"), index=False)

    fpr = float(np.mean(null_det >= a.min_stations))
    print("\n=== Summary ===")
    print(res.groupby(["class", "verdict"]).size().unstack(fill_value=0) if "class" in res else res["verdict"].value_counts())
    print(f"False-positive rate at random times (>= {a.min_stations} stations above their threshold): {fpr:.1%}")
    if "class" in res:
        print("\nShare 'real' by class:", (res.assign(ok=res.verdict == "real").groupby("class")["ok"].mean() * 100).round(0).to_dict())
    print("Detections per station:", {s: int(res["detected_at"].fillna("").str.contains(s).sum()) for s in coords})


if __name__ == "__main__":
    main()
