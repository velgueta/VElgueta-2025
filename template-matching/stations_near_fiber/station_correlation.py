import h5py
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
import numpy as np
import datetime
import pandas as pd
import obspy
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
import time
import glob
import os
import pytz
from tqdm import tqdm
import csv
import matplotlib.dates as mdates
import csv
import re


def correlate(s1, s2, mode="same"):

    if s1.shape != s2.shape:
        raise ValueError("s1 and s2 must have the same size!")


    sz = s1.shape[0]
    n_bits = 1 + int(np.log2(2 * sz - 1))
    fft_sz = 2 ** n_bits


    fft_s1 = np.fft.fft(s1, fft_sz, axis=0)
    fft_s2 = np.fft.fft(s2, fft_sz, axis=0)


    fft_s2_conj = np.conj(fft_s2)


    corr_fft = fft_s1 * fft_s2_conj


    corr = np.fft.ifft(corr_fft, axis=0)


    corr = np.vstack((corr[-(sz - 1):], corr[:sz]))


    norm1 = np.linalg.norm(s1, axis=0)
    norm2 = np.linalg.norm(s2, axis=0)
    norm_factor = norm1 * norm2


    eps = 1e-12
    norm_corr = np.divide(
        np.real(corr),
        norm_factor,
        out=np.full_like(corr, np.nan, dtype=float),
        where=(norm_factor > eps)
    )


    if mode == "full":
        pass
    elif mode == "same":
        norm_corr = norm_corr[int(sz/2):-int(sz/2)+1]

    return norm_corr



def window_and_correlate(template, data):

    all_corr = []


    window_length = template.shape[0]
    num_windows = int(data.shape[0] / window_length)


    for i in range(num_windows):

        start_index = i * window_length
        end_index = start_index + window_length
        window = data[start_index:end_index, :]


        corr = correlate(template, window)


        all_corr.append(corr)


    all_corr = np.stack(all_corr)

    return all_corr
