#!/usr/bin/env python
"""Figure S4: new event of 27 August 2023, 12:15 UTC, on stations and DAS.

Station data are downloaded from EarthScope. The one-minute DAS file
decimator_2023-08-27_12.15.00_UTC.h5 comes from the data archive of the paper.

  python plot_new_event_S4.py /path/to/decimator_2023-08-27_12.15.00_UTC.h5
"""
import os
import sys

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import h5py
import matplotlib.pyplot as plt
import numpy as np
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client
from scipy.signal import butter, filtfilt

START = UTCDateTime(2023, 8, 27, 12, 15, 0)
STATIONS = ["CC-COPP-BHZ", "CC-ARAT-BHZ", "UW-RER-HHZ", "UW-LON-HHZ"]
CHAN_MIN, CHAN_MAX = 900, 1600     # DAS channels shown in the image
CHANNELS = [998]                   # DAS channels shown as traces
BAND = (2, 10)                     # Hz
XLIM = (20, 40)                    # s after START


def get_stations():
    client, st = Client("IRIS"), Stream()
    for code in STATIONS:
        net, sta, cha = code.split("-")
        tr = client.get_waveforms(net, sta, "*", cha, START, START + 60)
        tr.detrend("linear")
        st += tr.merge()[0]
    return st


def get_das(path):
    with h5py.File(path, "r") as f:
        data = np.array(f["Acquisition/Raw[0]/RawData"][:, CHAN_MIN:CHAN_MAX], dtype=float)
        time = np.array(f["Acquisition/Raw[0]/RawDataTime"])
        attrs = dict(f["Acquisition"].attrs)
    fs = 2 * attrs["MaximumFrequency"]
    b, a = butter(2, BAND, "bp", fs=fs)
    return (time - time[0]) * 1e-6, filtfilt(b, a, data, axis=0), attrs["SpatialSamplingInterval"] / 1e3


def plot(st, ts, das, dx_km, out):
    fig = plt.figure(figsize=(24, 14))
    gs = fig.add_gridspec(2, 2, width_ratios=[3, 2])
    ax1, ax2, ax3 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    for i, tr in enumerate(st):
        t = tr.times() + (tr.stats.starttime - START)
        ax1.plot(t, tr.data / np.max(np.abs(tr.data)) + 2 * i, color="black", lw=2)
        ax1.text(XLIM[0] - 0.2, 2 * i, tr.stats.station, va="center", ha="right", fontsize=18, fontweight="bold")
    ax1.set_yticks([])
    for i, ch in enumerate(CHANNELS):
        ax2.plot(ts, das[:, ch - CHAN_MIN] + i * 2 * np.nanstd(das), lw=1.5, label=f"Channel {ch}")
    ax2.set_ylabel("DAS amplitude", fontsize=20)
    ax2.legend(fontsize=15)
    im = ax3.imshow(das.T, cmap="seismic", aspect="auto", vmin=-0.05, vmax=0.05,
                    extent=[ts[0], ts[-1], CHAN_MAX * dx_km, CHAN_MIN * dx_km])
    ax3.set_ylabel("Optical distance (km)", fontsize=20)
    fig.colorbar(im, ax=ax3, fraction=0.02, pad=0.04).set_label("DAS amplitude", fontsize=20)
    for ax, letter in zip((ax1, ax2, ax3), "abc"):
        ax.set_xlim(XLIM)
        ax.set_xlabel("Time (s)", fontsize=20)
        ax.tick_params(labelsize=15)
        ax.set_title(f"({letter})", loc="left", fontsize=20)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    plot(get_stations(), *get_das(sys.argv[1]), "S4_new_event.png")
