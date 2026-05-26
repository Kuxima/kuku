import os
import ast
import csv
import random
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

csv.field_size_limit(10 * 1024 * 1024)

PTBXL_SUPERCLASSES = {
    'NORM': 'Normal',
    'MI': 'Myocardial Infarction',
    'STTC': 'ST/T Change',
    'CD': 'Conduction Disturbance',
    'HYP': 'Hypertrophy',
}


class PTBXLDataset(Dataset):
    """PTB-XL ECG dataset with precomputed wavelet bands."""

    def __init__(self, data_dir, split='train', sampling_rate=100, task='superdiagnostic', augment=False):
        self.data_dir = data_dir
        self.sampling_rate = sampling_rate
        self.task = task
        self.augment = augment and (split == 'train')
        self._load_data(split)

    def _load_data(self, split):
        data_file = os.path.join(self.data_dir, f'{self.sampling_rate}Hz', f'{self.sampling_rate}Hz_data.npy')
        header_file = os.path.join(self.data_dir, 'ptbxl_database.csv')
        label_file = os.path.join(self.data_dir, 'scp_statements.csv')

        if not os.path.exists(data_file):
            raise FileNotFoundError(f"Data not found at {data_file}")

        self.data = np.load(data_file, mmap_mode='r')

        # Load wavelet bands
        band_dir = os.path.join(self.data_dir, f'{self.sampling_rate}Hz')
        band_files = {
            'band1': os.path.join(band_dir, 'wavelet_band1.npy'),
            'band2': os.path.join(band_dir, 'wavelet_band2.npy'),
            'band3': os.path.join(band_dir, 'wavelet_band3.npy'),
        }
        self.wavelet_bands = {}
        for name, path in band_files.items():
            if os.path.exists(path):
                self.wavelet_bands[name] = np.load(path, mmap_mode='r')
            else:
                self.wavelet_bands = None
                break

        # Load labels
        df = pd.read_csv(header_file)
        df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))

        scp_df = pd.read_csv(label_file, index_col=0)

        if self.task == 'superdiagnostic':
            df['label'] = df.scp_codes.apply(
                lambda x: self._aggregate_superclass(x, scp_df)
            )
            self.classes = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
        else:
            raise NotImplementedError("Full diagnostic support coming soon")

        # Split by fold
        if split == 'train':
            folds = [1, 2, 3, 4, 5, 6, 7, 8]
        elif split == 'val':
            folds = [9]
        elif split == 'test':
            folds = [10]
        else:
            raise ValueError(f"Unknown split: {split}")

        mask = df.strat_fold.isin(folds)
        df = df[mask].copy()
        # _row_idx is the original row index (0-based) for numpy array lookup
        df['_row_idx'] = df.index.values
        df = df.reset_index(drop=True)
        self.df = df

        # Precompute labels
        self.labels = np.zeros((len(self.df), len(self.classes)), dtype=np.float32)
        for i, row in self.df.iterrows():
            for cls in row['label']:
                if cls in self.classes:
                    self.labels[i, self.classes.index(cls)] = 1.0

    @staticmethod
    def _aggregate_superclass(scp_codes, scp_df):
        classes = set()
        for code, _ in scp_codes.items():
            if code in scp_df.index:
                diag_class = scp_df.loc[code, 'diagnostic_class']
                if pd.notna(diag_class):
                    classes.add(diag_class)
        if not classes:
            classes.add('NORM')
        return list(classes)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row_idx = self.df.iloc[idx]['_row_idx']
        signal = self.data[row_idx].astype(np.float32)
        label = self.labels[idx]

        # Normalize per-lead
        signal = (signal - signal.mean(axis=1, keepdims=True)) / (
            signal.std(axis=1, keepdims=True) + 1e-8
        )

        if self.wavelet_bands:
            bands = {
                name: torch.from_numpy(
                    self.wavelet_bands[name][row_idx].astype(np.float32)
                )
                for name in self.wavelet_bands
            }
        else:
            bands = self._compute_wavelet(torch.from_numpy(signal))

        if self.augment:
            signal, bands = self._augment(signal, bands)

        return {
            'signal': torch.from_numpy(signal.copy()),
            'label': torch.from_numpy(label),
            'bands': bands,
        }

    def _augment(self, signal, bands):
        """Apply ECG-specific augmentations consistently to signal and bands."""
        signal = torch.from_numpy(signal.copy())

        # Time flip (50%)
        if random.random() > 0.5:
            signal = signal.flip(dims=[-1])
            for k in bands:
                bands[k] = bands[k].flip(dims=[-1])

        # Amplitude scaling (0.8-1.2x)
        scale = random.uniform(0.8, 1.2)
        signal = signal * scale
        for k in bands:
            bands[k] = bands[k] * scale

        # Gaussian noise (only on raw signal)
        noise = torch.randn_like(signal) * 0.01
        signal = signal + noise

        # Random time shift (±20 samples)
        shift = random.randint(-20, 20)
        if shift != 0:
            signal = torch.roll(signal, shifts=shift, dims=-1)
            for k in bands:
                bands[k] = torch.roll(bands[k], shifts=shift, dims=-1)

        return signal.numpy(), bands

    def _compute_wavelet(self, signal):
        """Fallback: compute wavelet on the fly."""
        import pywt
        C, L = signal.shape
        signal_np = signal.numpy()
        bands = {'band1': torch.zeros(C, L), 'band2': torch.zeros(C, L), 'band3': torch.zeros(C, L)}
        for c in range(C):
            coeffs = pywt.wavedec(signal_np[c], 'db6', level=4)
            c1 = [np.zeros_like(x) for x in coeffs]; c1[-1] = coeffs[-1]; c1[-2] = coeffs[-2]
            bands['band1'][c] = torch.from_numpy(pywt.waverec(c1, 'db6')[:L].astype(np.float32))
            c2 = [np.zeros_like(x) for x in coeffs]; c2[-3] = coeffs[-3]
            bands['band2'][c] = torch.from_numpy(pywt.waverec(c2, 'db6')[:L].astype(np.float32))
            c3 = [np.zeros_like(x) for x in coeffs]; c3[0] = coeffs[0]; c3[1] = coeffs[1]
            bands['band3'][c] = torch.from_numpy(pywt.waverec(c3, 'db6')[:L].astype(np.float32))
        return bands
