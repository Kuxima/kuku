import os
import csv
import random
import numpy as np
import torch
from torch.utils.data import Dataset

CPSC2018_CLASSES = ['N', 'AF', 'IAVB', 'LBBB', 'RBBB', 'PAC', 'PVC', 'STD', 'STE']


class CPSC2018Dataset(Dataset):
    """CPSC2018 ECG dataset with precomputed wavelet bands."""

    def __init__(self, data_dir, split='train', sampling_rate=100, augment=False):
        self.data_dir = data_dir
        self.sampling_rate = sampling_rate
        self.augment = augment and (split == 'train')
        self.classes = CPSC2018_CLASSES
        self._load_data(split)

    def _load_data(self, split):
        sr_dir = os.path.join(self.data_dir, f'{self.sampling_rate}Hz')
        data_file = os.path.join(sr_dir, 'data.npy')
        labels_file = os.path.join(sr_dir, 'labels.npy')
        meta_file = os.path.join(self.data_dir, 'meta.csv')

        if not os.path.exists(data_file):
            raise FileNotFoundError(
                f"Preprocessed data not found at {data_file}. "
                f"Run: python src/data/preprocess_cpsc2018.py"
            )

        self.data = np.load(data_file, mmap_mode='r')
        self.all_labels = np.load(labels_file, mmap_mode='r')

        # Filter by split
        split_indices = []
        with open(meta_file, 'r') as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if row['split'] == split:
                    split_indices.append(i)
        self.indices = np.array(split_indices)

        # Load wavelet bands
        band_files = {
            'band1': os.path.join(sr_dir, 'wavelet_band1.npy'),
            'band2': os.path.join(sr_dir, 'wavelet_band2.npy'),
            'band3': os.path.join(sr_dir, 'wavelet_band3.npy'),
        }
        self.wavelet_bands = {}
        for name, path in band_files.items():
            if os.path.exists(path):
                self.wavelet_bands[name] = np.load(path, mmap_mode='r')
            else:
                self.wavelet_bands = None
                break

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        signal = self.data[real_idx].astype(np.float32)
        label = self.all_labels[real_idx].copy()

        # Per-lead normalization
        signal = (signal - signal.mean(axis=1, keepdims=True)) / (
            signal.std(axis=1, keepdims=True) + 1e-8
        )

        if self.wavelet_bands:
            bands = {
                name: torch.from_numpy(
                    self.wavelet_bands[name][real_idx].astype(np.float32)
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
        signal = torch.from_numpy(signal.copy())

        if random.random() > 0.5:
            signal = signal.flip(dims=[-1])
            for k in bands:
                bands[k] = bands[k].flip(dims=[-1])

        scale = random.uniform(0.8, 1.2)
        signal = signal * scale
        for k in bands:
            bands[k] = bands[k] * scale

        noise = torch.randn_like(signal) * 0.01
        signal = signal + noise

        shift = random.randint(-20, 20)
        if shift != 0:
            signal = torch.roll(signal, shifts=shift, dims=-1)
            for k in bands:
                bands[k] = torch.roll(bands[k], shifts=shift, dims=-1)

        return signal.numpy(), bands

    def _compute_wavelet(self, signal):
        import pywt
        C, L = signal.shape
        signal_np = signal.numpy()
        bands = {
            'band1': torch.zeros(C, L),
            'band2': torch.zeros(C, L),
            'band3': torch.zeros(C, L),
        }
        for c in range(C):
            coeffs = pywt.wavedec(signal_np[c], 'db6', level=4)
            c1 = [np.zeros_like(x) for x in coeffs]; c1[-1] = coeffs[-1]; c1[-2] = coeffs[-2]
            bands['band1'][c] = torch.from_numpy(pywt.waverec(c1, 'db6')[:L].astype(np.float32))
            c2 = [np.zeros_like(x) for x in coeffs]; c2[-3] = coeffs[-3]
            bands['band2'][c] = torch.from_numpy(pywt.waverec(c2, 'db6')[:L].astype(np.float32))
            c3 = [np.zeros_like(x) for x in coeffs]; c3[0] = coeffs[0]; c3[1] = coeffs[1]
            bands['band3'][c] = torch.from_numpy(pywt.waverec(c3, 'db6')[:L].astype(np.float32))
        return bands
