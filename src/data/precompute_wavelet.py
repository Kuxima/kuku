"""Precompute wavelet decomposition for all ECG records and save as numpy."""

import os, sys, csv, argparse
import numpy as np
import pywt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

csv.field_size_limit(10 * 1024 * 1024)

WAVELET = 'db6'
LEVEL = 4


def decompose_signal(signal, wavelet=WAVELET, level=LEVEL):
    """Decompose 12-lead ECG into 3 frequency sub-bands.

    Args:
        signal: (12, L) numpy array
    Returns:
        dict of {band_name: (12, L) numpy array}
    """
    C, L = signal.shape
    bands = {'band1': np.zeros((C, L), np.float32),
             'band2': np.zeros((C, L), np.float32),
             'band3': np.zeros((C, L), np.float32)}

    for c in range(C):
        coeffs = pywt.wavedec(signal[c], wavelet, level=level)
        # coeffs = [cA4, cD4, cD3, cD2, cD1]

        # Band1: D1+D2 (QRS, 12-50Hz)
        c1 = [np.zeros_like(x) for x in coeffs]
        c1[-1] = coeffs[-1]  # cD1
        c1[-2] = coeffs[-2]  # cD2
        bands['band1'][c] = pywt.waverec(c1, wavelet)[:L]

        # Band2: D3 (P wave/ST, 5-12Hz)
        c2 = [np.zeros_like(x) for x in coeffs]
        c2[-3] = coeffs[-3]  # cD3
        bands['band2'][c] = pywt.waverec(c2, wavelet)[:L]

        # Band3: D4+A4 (T wave/rhythm, 0-5Hz)
        c3 = [np.zeros_like(x) for x in coeffs]
        c3[0] = coeffs[0]  # cA4
        c3[1] = coeffs[1]  # cD4
        bands['band3'][c] = pywt.waverec(c3, wavelet)[:L]

    return bands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='ptbxl', choices=['ptbxl', 'cpsc2018'])
    parser.add_argument('--data_dir', default=None)
    args = parser.parse_args()

    if args.data_dir:
        data_dir = args.data_dir
    elif args.dataset == 'ptbxl':
        data_dir = 'data/raw/ptbxl'
    else:
        data_dir = 'data/raw/cpsc2018'

    print(f"Dataset: {args.dataset}, dir: {data_dir}")

    sr_dir = os.path.join(data_dir, '100Hz')
    if args.dataset == 'ptbxl':
        data_file = os.path.join(sr_dir, '100Hz_data.npy')
    else:
        data_file = os.path.join(sr_dir, 'data.npy')

    print("Loading ECG data...")
    data = np.load(data_file, mmap_mode='r')
    N = data.shape[0]
    print(f"Total records: {N}, shape: {data.shape}")

    # Check if already done
    if os.path.exists(os.path.join(sr_dir, 'wavelet_band1.npy')):
        print("Wavelet bands already exist. Checking sizes...")
        b1 = np.load(os.path.join(sr_dir, 'wavelet_band1.npy'), mmap_mode='r')
        if b1.shape[0] == N:
            print(f"Already complete: {b1.shape}")
            return

    print("Computing wavelet decomposition for all records...")

    L = data.shape[2]
    band1_all = np.zeros((N, 12, L), dtype=np.float32)
    band2_all = np.zeros((N, 12, L), dtype=np.float32)
    band3_all = np.zeros((N, 12, L), dtype=np.float32)

    for i in tqdm(range(N)):
        signal = data[i].astype(np.float32)
        # Per-lead normalization
        signal = (signal - signal.mean(axis=1, keepdims=True)) / (
            signal.std(axis=1, keepdims=True) + 1e-8
        )
        bands = decompose_signal(signal)
        band1_all[i] = bands['band1']
        band2_all[i] = bands['band2']
        band3_all[i] = bands['band3']

    # Save
    np.save(os.path.join(sr_dir, 'wavelet_band1.npy'), band1_all)
    np.save(os.path.join(sr_dir, 'wavelet_band2.npy'), band2_all)
    np.save(os.path.join(sr_dir, 'wavelet_band3.npy'), band3_all)

    print(f"Saved: band1 {band1_all.shape}, band2 {band2_all.shape}, band3 {band3_all.shape}")
    total_size = sum(os.path.getsize(os.path.join(sr_dir, f'wavelet_band{i}.npy')) for i in [1, 2, 3])
    print(f"Total disk: {total_size / 1e9:.2f} GB")


if __name__ == '__main__':
    main()
