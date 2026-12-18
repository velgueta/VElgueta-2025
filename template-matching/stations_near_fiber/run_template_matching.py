import os, glob, csv, h5py, numpy as np
from tqdm import tqdm
from multiprocessing import Pool
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from scipy.signal import butter, filtfilt




TEMPLATE_DIR = "/data/data4/veronica-scratch-rainier/swarm_august2023/templates-files/seis"
CC_BASE_DIR  = os.environ["RAINIER_STATION_TM_CC_OUTPUT"]





COMMON_STATIONS = ["CC-KAUT-BHZ","UW-LON-HHZ","CC-MILD-BHZ","CC-PARA-BHZ","CC-MILD-BHZ","UW-RER-HHZ"]
TARGET_FS = 50.0
LOW_CUT, HIGH_CUT = 2.0, 10.0
TEMPLATE_SECONDS = 5


MATCH_START = UTCDateTime("2023-08-23T21:00:00")
MATCH_END   = UTCDateTime("2023-11-23T21:00:00")

client = Client("IRIS")


from station_analysis import compute_correlations_seis




def load_seis_template_matrix(h5_path, station_order):
    with h5py.File(h5_path, "r") as h5:
        traces, fs = [], None
        for sta in station_order:
            if sta not in h5:
                raise ValueError(f"Station {sta} not in {h5_path}")
            dset = h5[sta]
            data = dset[()]
            traces.append(data)
            this_fs = float(dset.attrs["sampling_rate"])
            if fs is None:
                fs = this_fs
            elif abs(fs - this_fs) > 1e-6:
                raise ValueError(f"Sampling rate mismatch for {sta}: {this_fs} vs {fs}")
        template = np.column_stack(traces)
    return template, fs, station_order

def fetch_continuous_block(t_start, t_end, station_order, n_samples_expected):
    traces, has_data = [], []

    for sta_str in station_order:
        net, sta, cha = sta_str.split("-")
        try:
            st = client.get_waveforms(net, sta, "*", cha, t_start, t_end)
        except Exception as e:
            print(f"[no data] {sta_str}: {e}")
            traces.append(None); has_data.append(False); continue
        if len(st) == 0:
            print(f"[empty] {sta_str}")
            traces.append(None); has_data.append(False); continue

        tr = st[0]
        tr.detrend("linear")
        fs = tr.stats.sampling_rate


        if abs(fs - 100.0) < 1e-6:
            tr.decimate(factor=2, no_filter=False)
        elif abs(fs - TARGET_FS) < 1e-6:
            pass
        else:
            print(f"[skip] {sta_str}: unexpected fs={fs} Hz")
            traces.append(None); has_data.append(False); continue


        tr.filter("bandpass", freqmin=LOW_CUT, freqmax=HIGH_CUT, corners=4, zerophase=True)

        data = tr.data.astype(np.float32)

        if len(data) > n_samples_expected:
            data = data[:n_samples_expected]
        elif len(data) < n_samples_expected:
            pad = np.zeros(n_samples_expected - len(data), dtype=data.dtype)
            data = np.concatenate([data, pad])

        traces.append(data); has_data.append(True)

    for i, arr in enumerate(traces):
        if arr is None:
            traces[i] = np.zeros(n_samples_expected, dtype=np.float32)

    data_filt = np.column_stack(traces)
    return data_filt, TARGET_FS, np.array(has_data, dtype=bool)






_G_DATA = None
_G_FS   = None
_G_HAS  = None
_G_T0   = None
_G_OUTROOT = None

def worker_do_one(h5_path):
    """Process one template: compute cc, write cc_<block>.npy chunks, return a small summary."""
    tpl_id = os.path.basename(h5_path).split("_templates")[0]
    template, fs_t, _ = load_seis_template_matrix(h5_path, COMMON_STATIONS)

    times_sec, cc_net, n_active, cc_by_sta = compute_correlations_seis(
        template, _G_DATA, _G_FS, has_data_mask=_G_HAS, min_active=3
    )

    outdir = os.path.join(_G_OUTROOT, tpl_id)
    os.makedirs(outdir, exist_ok=True)

    block_start = (np.floor(times_sec / 60.0) * 60.0).astype(int)

    for bs in np.unique(block_start):
        sel    = (block_start == bs)
        t_rel  = (times_sec[sel] - bs).astype(float)
        cc_blk = cc_net[sel].astype(float)

        k = int((_G_T0 - _G_TREF)) // 60 + int(bs) // 60

        np.save(
            os.path.join(outdir, f"cc_{k:06d}.npy"),
            {
                "t_block_start_utc": (_G_T0 + float(bs)).isoformat(),
                "times_sec":  t_rel,
                "cc_windows": cc_blk,
            },
    )


    mx = int(np.nanargmax(cc_net))
    return tpl_id, float(cc_net[mx]), (_G_T0 + mx / TARGET_FS).isoformat(), int(n_active[mx])




def main():
    cc_out_root = os.path.join(
        CC_BASE_DIR,
        f"CC_{int(TEMPLATE_SECONDS)}sec-tem_{MATCH_START.strftime('%Y-%m-%d_%H.%M')}-{MATCH_END.strftime('%Y-%m-%d_%H.%M')}"
    )
    os.makedirs(cc_out_root, exist_ok=True)
    print("[cc] writing cc_*.npy under:", cc_out_root)

    template_files = sorted(glob.glob(os.path.join(TEMPLATE_DIR, "*/*_templates.h5")))
    if not template_files:
        raise RuntimeError(f"No *_templates.h5 files found under {TEMPLATE_DIR}")
    print(f"[cc] {len(template_files)} templates")


    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


    global _G_DATA, _G_FS, _G_HAS, _G_T0, _G_OUTROOT, _G_TREF
    _G_OUTROOT = cc_out_root
    _G_TREF = MATCH_START

    STEP_SEC = 86400
    t0 = MATCH_START

    results = []

    while t0 < MATCH_END:
        t1 = min(t0 + STEP_SEC, MATCH_END)
        duration_sec = float(t1 - t0)
        n_samples_expected = int(round(duration_sec * TARGET_FS))

        print(f"[cc] fetching block {t0.isoformat()} -> {t1.isoformat()}  ({duration_sec/3600:.1f} h)")
        data_filt, fs_block, has_data = fetch_continuous_block(
            t0, t1, COMMON_STATIONS, n_samples_expected
        )
        print(f"[cc] block data shape: {data_filt.shape}, fs={fs_block} Hz, active={has_data.sum()}/{len(has_data)}")

        _G_DATA, _G_FS, _G_HAS, _G_T0 = data_filt, fs_block, has_data, t0

        print("[cc] correlating templates for this block ...")
        with Pool(processes=5) as pool:
            for tpl_id, mx_cc, mx_iso, n_act in tqdm(
                pool.imap_unordered(worker_do_one, template_files),
                total=len(template_files),
                desc=f"templates {t0.strftime('%Y-%m-%d')}",
                unit="tpl",
            ):
                results.append((tpl_id, mx_cc, mx_iso, n_act))

        t0 = t1


    summary_csv = os.path.join(
        cc_out_root,
        f"summary_maxcc_{MATCH_START.strftime('%Y%m%dT%H%M%S')}_{MATCH_END.strftime('%Y%m%dT%H%M%S')}.csv",
    )


    best = {}
    for tpl_id, mx_cc, mx_iso, n_act in results:
        if (tpl_id not in best) or (mx_cc > best[tpl_id][0]):
            best[tpl_id] = (mx_cc, mx_iso, n_act)

    with open(summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["template_event","max_cc","det_time_iso","n_active"])
        for tpl_id, (mx_cc, mx_iso, n_act) in sorted(best.items(), key=lambda kv: -kv[1][0]):
            w.writerow([tpl_id, f"{mx_cc:.3f}", mx_iso, n_act])

    print("[cc] summary →", summary_csv)
    print("[cc] done.")

if __name__ == "__main__":
    main()
