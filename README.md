# WaveResFreq: Band-Adaptive Multi-Scale ResNet with Wavelet Decomposition for Multi-Label ECG Classification

Official code repository for the paper:

> **WaveResFreq: Band-Adaptive Multi-Scale ResNet with Wavelet Decomposition for Multi-Label ECG Classification**
> Submitted to *Expert Systems with Applications* (Elsevier)

---

## Overview

WaveResFreq integrates discrete wavelet transform (DWT) frequency decomposition with a time-domain convolutional backbone through **progressive cross-frequency feature injection** for multi-label 12-lead ECG classification.

Key features:
- **Band-adaptive processing**: 3 clinically motivated frequency bands (QRS 12–50 Hz, P/ST 5–12 Hz, T/rhythm 0–5 Hz)
- **Progressive injection**: Gated residual modulation at multiple backbone stages
- **Parameter-efficient**: 999,173 parameters, 985M FLOPs, 5.11 ms inference

**Results:**
| Dataset | Classes | AUC | AUPRC | F1 |
|---------|---------|-----|-------|----|
| PTB-XL | 5 | **0.904** | 0.769 | 0.686 |
| CPSC2018 | 9 | **0.951** | 0.788 | 0.723 |

---

## Repository Structure

```
WaveResFreq/
├── src/
│   ├── models/
│   │   ├── waveresfreq.py          # WaveResFreq (proposed model)
│   │   ├── waveresnet_v2.py        # WaveResNet baseline
│   │   ├── mswaveresnet.py         # MSWaveResNet baseline
│   │   ├── wavelet_decomp.py       # DWT utilities
│   │   └── baselines/
│   │       ├── resnet1d.py         # ResNet1D
│   │       ├── bilstm.py           # BiLSTM
│   │       ├── transformer_ecg.py  # Transformer
│   │       └── wavelet_cnn.py      # WaveletCNN
│   ├── data/
│   │   ├── ptbxl_dataset.py        # PTB-XL dataloader
│   │   ├── cpsc2018_dataset.py     # CPSC2018 dataloader
│   │   ├── precompute_wavelet.py   # Offline DWT precomputation
│   │   └── preprocess_cpsc2018.py  # CPSC2018 resampling
│   ├── experiments/
│   │   ├── run_baselines.py        # Main training script (all models)
│   │   ├── run_ablation.py         # Ablation experiments (WaveResFreq variants)
│   │   ├── significance_tests.py   # Paired t-tests (Table 5)
│   │   └── benchmark_efficiency.py # FLOPs/latency benchmark (Table 5)
│   ├── visualization/
│   │   └── generate_figures.py     # Reproduce all paper figures
│   └── utils/
│       └── metrics.py              # AUC, AUPRC, F1, etc.
├── results/                        # Pre-computed results (JSON)
│   ├── ptbxl/                      # PTB-XL per-seed results (7 models × 3 seeds)
│   ├── cpsc2018/                   # CPSC2018 per-seed results (7 models × 3 seeds)
│   ├── ablation_summary.json       # Ablation study results
│   └── multiseed_summary.json      # Aggregated mean±std across seeds
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites

- Python 3.10+
- CUDA 12.x compatible GPU
- ~16 GB GPU VRAM (tested on NVIDIA RTX 5080)

### Installation

```bash
git clone https://github.com/[username]/WaveResFreq.git
cd WaveResFreq
pip install -r requirements.txt
```

### Datasets

1. **PTB-XL** — Download from [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) (100 Hz version)
   - Extract to `data/raw/ptbxl/`

2. **CPSC2018** — Download from [China Physiological Signal Challenge](http://2018.icbeb.org/Challenge.html)
   - Extract to `data/raw/cpsc2018/`

### Preprocessing

```bash
# Resample CPSC2018 to 100 Hz
python src/data/preprocess_cpsc2018.py

# Precompute wavelet decomposition for both datasets
python src/data/precompute_wavelet.py --dataset ptbxl
python src/data/precompute_wavelet.py --dataset cpsc2018
```

---

## Reproducing Experiments

### 1. Train Models (Tables 2 & 3)

```bash
# WaveResFreq (proposed)
python src/experiments/run_baselines.py --model waveresfreq --dataset ptbxl
python src/experiments/run_baselines.py --model waveresfreq --dataset cpsc2018

# Baselines
python src/experiments/run_baselines.py --model resnet1d --dataset ptbxl
python src/experiments/run_baselines.py --model bilstm --dataset ptbxl
# ... (repeat for each model/dataset/seed combination)
```

Available models: `waveresfreq`, `resnet1d`, `bilstm`, `transformer`, `wavelet_cnn`, `waveresnet_v2`, `mswaveresnet`

### 2. Ablation Study (Table 4)

```bash
# Run individual ablation variants
python src/experiments/run_ablation.py --model_name full --dataset ptbxl
python src/experiments/run_ablation.py --model_name no_bands --dataset ptbxl
python src/experiments/run_ablation.py --model_name no_injection --dataset cpsc2018
python src/experiments/run_ablation.py --model_name no_progressive --dataset cpsc2018
python src/experiments/run_ablation.py --model_name no_adaptive --dataset cpsc2018
```

### 3. Statistical Significance (Table 5)

```bash
python src/experiments/significance_tests.py
```

### 4. Efficiency Benchmark (Table 5)

```bash
python src/experiments/benchmark_efficiency.py
```

### 5. Reproduce Paper Figures

```bash
python src/visualization/generate_figures.py
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{waveresfreq2026,
  title   = {WaveResFreq: Band-Adaptive Multi-Scale {ResNet} with Wavelet Decomposition for Multi-Label {ECG} Classification},
  author  = {[Author 1] and [Author 2]},
  journal = {Expert Systems with Applications},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgements

- [PTB-XL dataset](https://physionet.org/content/ptb-xl/1.0.3/) — Wagner et al., Scientific Data, 2020
- [CPSC2018](http://2018.icbeb.org/Challenge.html) — China Physiological Signal Challenge 2018
- [PyWavelets](https://pywavelets.readthedocs.io/) — Lee et al., JOSS, 2019
