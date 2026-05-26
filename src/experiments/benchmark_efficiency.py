"""Benchmark model efficiency: parameters, FLOPs, and inference time."""

import json
import os
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

sys.path.insert(0, PROJECT_ROOT)

DATASET_CLASSES = {
    'ptbxl': ('src.data.ptbxl_dataset', 'PTBXLDataset', 5),
    'cpsc2018': ('src.data.cpsc2018_dataset', 'CPSC2018Dataset', 9),
}


def build_model(model_name, n_classes, hidden_dim=96, dropout=0.2):
    if model_name == 'resnet1d':
        from src.models.baselines.resnet1d import ResNet1D
        return ResNet1D(n_leads=12, n_classes=n_classes, hidden_dim=hidden_dim, n_blocks=8, dropout=dropout)
    elif model_name == 'bilstm':
        from src.models.baselines.bilstm import BiLSTMECG
        return BiLSTMECG(n_leads=12, n_classes=n_classes, hidden_dim=128, n_layers=3, dropout=0.2)
    elif model_name == 'transformer':
        from src.models.baselines.transformer_ecg import TransformerECG
        return TransformerECG(n_leads=12, n_classes=n_classes, d_model=128, n_heads=4, n_layers=4, dropout=0.2)
    elif model_name == 'wavelet_cnn':
        from src.models.baselines.wavelet_cnn import WaveletCNN
        return WaveletCNN(n_leads=12, n_classes=n_classes, hidden_dim=96, dropout=0.2)
    elif model_name == 'mswaveresnet':
        from src.models.mswaveresnet import MSWaveResNet
        return MSWaveResNet(n_leads=12, n_classes=n_classes, hidden_dim=hidden_dim, n_blocks=8,
                            band_dim=hidden_dim // 4, band_blocks=2, dropout=dropout)
    elif model_name == 'waveresnet_v2':
        from src.models.waveresnet_v2 import WaveResNetV2
        return WaveResNetV2(n_leads=12, n_classes=n_classes, hidden_dim=hidden_dim, n_blocks=8, dropout=dropout)
    elif model_name == 'waveresfreq':
        from src.models.waveresfreq import WaveResFreq
        return WaveResFreq(n_leads=12, n_classes=n_classes, hidden_dim=hidden_dim, n_blocks=6,
                           band_dim=hidden_dim // 3, band_blocks=4, dropout=dropout)
    else:
        raise ValueError(f"Unknown model: {model_name}")


WAVELET_MODELS = {'wavelet_cnn', 'mswaveresnet', 'waveresnet_v2', 'waveresfreq'}


def make_dummy_input(batch_size=1, seq_len=1000, n_leads=12):
    signal = torch.randn(batch_size, n_leads, seq_len)
    bands = {
        'band1': torch.randn(batch_size, n_leads, seq_len),
        'band2': torch.randn(batch_size, n_leads, seq_len),
        'band3': torch.randn(batch_size, n_leads, seq_len),
    }
    return signal, bands


def forward_pass(model, signal, bands, model_name):
    if model_name in WAVELET_MODELS:
        return model(signal, wavelet_bands=bands)
    return model(signal)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_flops(model, signal, bands, model_name):
    try:
        from thop import profile, clever_format
        if model_name in WAVELET_MODELS:
            flops, params = profile(model, inputs=(signal, bands), verbose=False)
        else:
            flops, params = profile(model, inputs=(signal,), verbose=False)
        return flops
    except Exception as e:
        print(f"  [WARN] thop failed for {model_name}: {e}")
        return None


def measure_latency(model, signal, bands, model_name, device, n_warmup=50, n_runs=200):
    model = model.to(device).eval()
    signal = signal.to(device)
    bands = {k: v.to(device) for k, v in bands.items()}

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = forward_pass(model, signal, bands, model_name)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Measure
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = forward_pass(model, signal, bands, model_name)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    times = np.array(times)
    return {
        'mean_ms': float(np.mean(times) * 1000),
        'std_ms': float(np.std(times) * 1000),
        'median_ms': float(np.median(times) * 1000),
        'p95_ms': float(np.percentile(times, 95) * 1000),
    }


def main():
    models = ['waveresfreq', 'waveresnet_v2', 'mswaveresnet', 'wavelet_cnn',
              'resnet1d', 'bilstm', 'transformer']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    results = {}

    print(f"{'Model':<20} {'Params':>12} {'FLOPs':>14} {'Latency(ms)':>14} {'Throughput':>14}")
    print("-" * 80)

    for model_name in models:
        model = build_model(model_name, n_classes=5, hidden_dim=96, dropout=0.2)
        total_params, trainable_params = count_params(model)
        signal, bands = make_dummy_input(batch_size=1)

        flops = measure_flops(model, signal.clone(), {k: v.clone() for k, v in bands.items()}, model_name)

        lat = measure_latency(model, signal.clone(), {k: v.clone() for k, v in bands.items()},
                              model_name, device)

        throughput = 1000.0 / lat['mean_ms'] if lat['mean_ms'] > 0 else 0

        flops_str = f"{flops / 1e6:.1f}M" if flops else "N/A"
        print(f"{model_name:<20} {total_params:>12,} {flops_str:>14} "
              f"{lat['mean_ms']:>10.2f}±{lat['std_ms']:.2f} {throughput:>10.1f} seq/s")

        results[model_name] = {
            'params': total_params,
            'trainable_params': trainable_params,
            'flops': flops,
            'latency': lat,
            'throughput_seqs_per_sec': throughput,
        }

    # Save
    out_path = os.path.join(PROJECT_ROOT, 'results', 'efficiency_benchmark.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    # LaTeX table
    print(f"\n% LaTeX efficiency table")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Model complexity comparison}")
    print(r"\begin{tabular}{lrrrr}")
    print(r"\toprule")
    print(r"Model & Params & FLOPs & Latency (ms) & Throughput (seq/s) \\")
    print(r"\midrule")
    for model_name in models:
        r = results[model_name]
        p = r['params']
        f_val = r['flops']
        f_str = f"{f_val/1e6:.1f}M" if f_val else "N/A"
        lat = r['latency']['mean_ms']
        tp = r['throughput_seqs_per_sec']
        print(f"{model_name.replace('_', '\\_')} & {p:,} & {f_str} & {lat:.2f} & {tp:.1f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == '__main__':
    main()
