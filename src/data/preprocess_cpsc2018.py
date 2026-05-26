"""Preprocess CPSC2018 ECG data: resample 500Hz -> 100Hz, pad/truncate to 10s, create splits.

Supports two label sources:
1. .hea files with #Dx: field (SNOMED CT codes) — Kaggle/PhysioNet format
2. REFERENCE.csv — Original challenge format

Expected raw data structure:
    data/raw/cpsc2018/Training_WFDB/
    ├── A0001.mat
    ├── A0001.hea   (#Dx: 59118001)
    ├── ...
    └── REFERENCE.csv (optional)

Output:
    data/raw/cpsc2018/
    ├── 100Hz/
    │   ├── data.npy       (N, 12, 1000)
    │   └── labels.npy     (N, 9)
    └── meta.csv           (record_id, N, AF, IAVB, ..., split)
"""

import os
import sys
import csv
import argparse
import numpy as np
from scipy.signal import resample as scipy_resample
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

CPSC2018_CLASSES = ['N', 'AF', 'IAVB', 'LBBB', 'RBBB', 'PAC', 'PVC', 'STD', 'STE']

# SNOMED CT code -> CPSC2018 class name
SNOMED_TO_CLASS = {
    '426783006': 'N',      # Sinus rhythm / Normal
    '164889003': 'AF',     # Atrial fibrillation
    '270492004': 'IAVB',   # First degree AV block
    '164909002': 'LBBB',   # Left bundle branch block
    '59118001':  'RBBB',   # Right bundle branch block
    '284470004': 'PAC',    # Premature atrial contraction
    '164884008': 'PVC',    # Premature ventricular contraction
    '429622005': 'STD',    # ST segment depression
    '164931005': 'STE',    # ST segment elevation
}

ORIG_SR = 500
TARGET_SR = 100
TARGET_LENGTH = 1000


def load_ecg(filepath):
    """Load 12-lead ECG from .mat file. Returns (12, L) float64 array."""
    import wfdb
    record = wfdb.rdrecord(filepath.replace('.mat', ''))
    return record.p_signal.T.astype(np.float64)


def resample_ecg(signal, target_length=TARGET_LENGTH):
    """Resample from 500Hz to 100Hz, pad/truncate to target_length."""
    C, L = signal.shape
    new_L = int(L * TARGET_SR / ORIG_SR)
    resampled = scipy_resample(signal, new_L, axis=1)

    if resampled.shape[1] >= target_length:
        return resampled[:, :target_length].astype(np.float32)
    else:
        padded = np.zeros((C, target_length), dtype=np.float32)
        padded[:, :resampled.shape[1]] = resampled
        return padded


def parse_labels_from_hea(data_dir, mat_files):
    """Read Dx field from .hea files. Returns {record_id: [class_name, ...]}."""
    labels = {}
    for fname in mat_files:
        rid = fname.replace('.mat', '')
        hea_path = os.path.join(data_dir, rid + '.hea')
        with open(hea_path, 'r') as f:
            for line in f:
                if line.startswith('#Dx:'):
                    codes = line.split(':')[1].strip().split(',')
                    class_names = []
                    for code in codes:
                        code = code.strip()
                        if code in SNOMED_TO_CLASS:
                            class_names.append(SNOMED_TO_CLASS[code])
                    if class_names:
                        labels[rid] = class_names
                    break
    return labels


def parse_reference_csv(ref_path):
    """Parse REFERENCE.csv. Returns {record_id: [label1, label2, ...]}."""
    labels = {}
    with open(ref_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            record_id = row[0].strip()
            record_labels = [x.strip() for x in row[1:] if x.strip()]
            labels[record_id] = record_labels
    return labels


def main():
    parser = argparse.ArgumentParser(description='Preprocess CPSC2018 ECG data')
    parser.add_argument('--data_dir', default='data/raw/cpsc2018/Training_WFDB')
    parser.add_argument('--out_dir', default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir or os.path.dirname(data_dir.rstrip('/\\'))

    mat_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.mat')])
    print(f"Found {len(mat_files)} .mat files")

    # Get labels: try .hea first, then CSV
    ref_labels = parse_labels_from_hea(data_dir, mat_files)
    if not ref_labels:
        for name in ['REFERENCE.csv', 'REF_V1.csv', 'reference.csv', 'REF.csv']:
            candidate = os.path.join(data_dir, name)
            if os.path.exists(candidate):
                ref_labels = parse_reference_csv(candidate)
                print(f"Using reference: {candidate}")
                break

    if not ref_labels:
        raise FileNotFoundError("No labels found. Expected #Dx in .hea files or REFERENCE.csv")

    mat_files = [f for f in mat_files if f.replace('.mat', '') in ref_labels]
    print(f"Records with labels: {len(mat_files)}")

    # Process
    N = len(mat_files)
    all_data = np.zeros((N, 12, TARGET_LENGTH), dtype=np.float32)
    all_labels = np.zeros((N, len(CPSC2018_CLASSES)), dtype=np.float32)
    record_ids = []
    valid_mask = np.ones(N, dtype=bool)

    for i, fname in enumerate(tqdm(mat_files, desc="Processing")):
        rid = fname.replace('.mat', '')
        filepath = os.path.join(data_dir, fname)
        try:
            signal = load_ecg(filepath)
            all_data[i] = resample_ecg(signal)
        except Exception as e:
            print(f"  WARN: skip {fname}: {e}")
            valid_mask[i] = False
            continue

        record_ids.append(rid)
        for lbl in ref_labels[rid]:
            if lbl in CPSC2018_CLASSES:
                all_labels[i, CPSC2018_CLASSES.index(lbl)] = 1.0

    all_data = all_data[valid_mask]
    all_labels = all_labels[valid_mask]
    N = len(all_data)

    # Stratified split
    first_label = np.argmax(all_labels, axis=1)
    indices = np.arange(N)

    train_idx, temp_idx = train_test_split(
        indices, test_size=0.2, random_state=args.seed, stratify=first_label
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=args.seed, stratify=first_label[temp_idx]
    )

    splits = np.empty(N, dtype='U5')
    splits[train_idx] = 'train'
    splits[val_idx] = 'val'
    splits[test_idx] = 'test'

    # Save
    sr_dir = os.path.join(out_dir, f'{TARGET_SR}Hz')
    os.makedirs(sr_dir, exist_ok=True)

    np.save(os.path.join(sr_dir, 'data.npy'), all_data)
    np.save(os.path.join(sr_dir, 'labels.npy'), all_labels)

    meta_path = os.path.join(out_dir, 'meta.csv')
    with open(meta_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['record_id'] + CPSC2018_CLASSES + ['split'])
        for i in range(N):
            row = [record_ids[i]] + [int(all_labels[i, j]) for j in range(len(CPSC2018_CLASSES))] + [splits[i]]
            writer.writerow(row)

    print(f"\nSaved: data {all_data.shape}, labels {all_labels.shape}")
    print(f"Split — Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    print("\nLabel distribution:")
    for j, cls in enumerate(CPSC2018_CLASSES):
        n = int(all_labels[:, j].sum())
        print(f"  {cls:5s}: {n}")


if __name__ == '__main__':
    main()
