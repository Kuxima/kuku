"""Generate all paper figures with Nature-style formatting.

Usage:
    python src/visualization/generate_figures.py
    python src/visualization/generate_figures.py --fig 3  # generate only Fig. 3
"""

import argparse
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, PROJECT_ROOT)

# ─── Nature-style matplotlib config ──────────────────────────────────────────

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyBboxPatch
import matplotlib.gridspec as gridspec

# Nature-style: clean, compact, high readability
rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7,
    'axes.linewidth': 0.5,
    'axes.labelsize': 8,
    'axes.titlesize': 8,
    'axes.titlepad': 4,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'legend.fontsize': 6,
    'legend.frameon': False,
    'legend.handlelength': 1.5,
    'lines.linewidth': 1.0,
    'lines.markersize': 3,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# Color palette (Nature-friendly, colorblind-safe)
COLORS = {
    'waveresfreq':   '#E64B35',  # Nature red (primary / ours)
    'waveresnet_v2': '#4DBBD5',  # Nature cyan
    'mswaveresnet':  '#00A087',  # Nature teal
    'wavelet_cnn':   '#3C5488',  # Nature blue
    'resnet1d':      '#F39B7F',  # Nature salmon
    'bilstm':        '#8491B4',  # Nature grey-blue
    'transformer':   '#91D1C2',  # Nature mint
}

DISPLAY_NAMES = {
    'waveresfreq':   'WaveResFreq',
    'waveresnet_v2': 'WaveResNet',
    'mswaveresnet':  'MSWaveResNet',
    'wavelet_cnn':   'WaveletCNN',
    'resnet1d':      'ResNet1D',
    'bilstm':        'BiLSTM',
    'transformer':   'Transformer',
}

MODELS = ['waveresfreq', 'waveresnet_v2', 'mswaveresnet', 'wavelet_cnn', 'resnet1d', 'bilstm', 'transformer']

PTBXL_CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
CPSC_CLASSES = ['N', 'AF', 'IAVB', 'LBBB', 'RBBB', 'PAC', 'PVC', 'STD', 'STE']

FIGURE_DIR = os.path.join(PROJECT_ROOT, 'paper', 'figures')


# ─── Data loading helpers ────────────────────────────────────────────────────

def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_multiseed():
    return load_json(os.path.join(PROJECT_ROOT, 'results', 'multiseed_summary.json'))


def load_per_class():
    return load_json(os.path.join(PROJECT_ROOT, 'results', 'multiseed_per_class.json'))


def load_ablation():
    return load_json(os.path.join(PROJECT_ROOT, 'results', 'ablation_summary.json'))


def load_efficiency():
    return load_json(os.path.join(PROJECT_ROOT, 'results', 'efficiency_benchmark.json'))


def load_significance():
    return load_json(os.path.join(PROJECT_ROOT, 'results', 'significance_tests.json'))


def load_history(model, dataset, seed=42):
    path = os.path.join(PROJECT_ROOT, 'results', dataset, f'{model}_seed{seed}_results.json')
    return load_json(path).get('history', [])


# ─── Figure 2: Wavelet decomposition visualization ───────────────────────────

def fig_wavelet_decomposition():
    """(a) raw ECG (b) Band1 (c) Band2 (d) Band3."""
    from src.data.ptbxl_dataset import PTBXLDataset

    ds = PTBXLDataset(os.path.join(PROJECT_ROOT, 'data', 'raw', 'ptbxl'), split='test')
    sample = ds[0]
    signal = sample['signal'].numpy()  # (12, 1000)
    bands = {k: v.numpy() for k, v in sample['bands'].items()}

    lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    t = np.arange(signal.shape[1]) / 100.0  # 100Hz → seconds

    fig, axes = plt.subplots(4, 1, figsize=(7.2, 5.5), height_ratios=[1.3, 1, 1, 1])
    fig.subplots_adjust(hspace=0.35)

    titles = [
        '(a) Raw 12-Lead ECG',
        '(b) Band 1: QRS Complex (12–50 Hz)',
        '(c) Band 2: P Wave / ST Segment (5–12 Hz)',
        '(d) Band 3: T Wave / Rhythm (0–5 Hz)',
    ]
    data_arrays = [signal, bands['band1'], bands['band2'], bands['band3']]

    for ax, title, data in zip(axes, titles, data_arrays):
        offset = 0
        offsets = []
        for i in range(12):
            lead = data[i]
            scale = np.max(np.abs(lead)) if np.max(np.abs(lead)) > 0 else 1
            ax.plot(t, lead / scale * 0.8 + offset, color='#333333', linewidth=0.3, alpha=0.85)
            offsets.append(offset)
            offset -= 1.6
        ax.set_yticks(offsets)
        ax.set_yticklabels(lead_names, fontsize=5.5)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=7)
        ax.set_xlim(0, t[-1])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[-1].set_xlabel('Time (s)')
    save(fig, 'fig2_wavelet_decomposition.pdf')
    plt.close(fig)


# ─── Figure 3: Main comparison bar chart ─────────────────────────────────────

def fig_main_comparison():
    """(a) PTB-XL AUC bar (b) CPSC2018 AUC bar with significance markers."""
    ms = load_multiseed()
    sig = load_significance()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))

    for ax, dataset, title in [(ax1, 'ptbxl', '(a) PTB-XL'), (ax2, 'cpsc2018', '(b) CPSC2018')]:
        names, means, stds, colors = [], [], [], []
        for m in MODELS:
            d = ms[dataset][m]['auc']
            names.append(DISPLAY_NAMES[m])
            means.append(d['mean'])
            stds.append(d['std'])
            colors.append(COLORS[m])

        x = np.arange(len(names))
        bars = ax.bar(x, means, yerr=stds, width=0.65, color=colors, edgecolor='white',
                      linewidth=0.5, capsize=2, error_kw={'linewidth': 0.5})

        # Highlight ours
        bars[0].set_edgecolor('#E64B35')
        bars[0].set_linewidth(1.2)

        ax.set_ylabel('AUC')
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=35, ha='right', fontsize=5.5)
        ax.set_ylim(0.80, 1.0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Value labels + significance markers
        baselines = MODELS[1:]
        for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
            y_top = bar.get_height() + std + 0.002
            if i == 0:
                # WaveResFreq: no sig marker on itself
                ax.text(bar.get_x() + bar.get_width() / 2, y_top,
                        f'{mean:.3f}', ha='center', va='bottom', fontsize=5)
            else:
                # Baseline: add significance marker vs WaveResFreq
                p = sig[dataset][baselines[i - 1]]['auc']['p_ttest']
                if p < 0.001:
                    marker = ' ***'
                elif p < 0.01:
                    marker = ' **'
                elif p < 0.05:
                    marker = ' *'
                else:
                    marker = ' n.s.'
                ax.text(bar.get_x() + bar.get_width() / 2, y_top,
                        f'{mean:.3f}{marker}', ha='center', va='bottom', fontsize=4.5)

    fig.subplots_adjust(wspace=0.35)
    save(fig, 'fig3_main_comparison.pdf')
    plt.close(fig)


# ─── Figure 4: ROC curves ────────────────────────────────────────────────────

def fig_roc_curves():
    """(a) PTB-XL per-class ROC (b) CPSC2018 per-class ROC for WaveResFreq."""
    import torch
    from src.experiments.run_baselines import _forward, WAVELET_MODELS

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    fig.subplots_adjust(wspace=0.3)

    datasets_info = [
        ('ptbxl', PTBXL_CLASSES, '(a) PTB-XL', ax1),
        ('cpsc2018', CPSC_CLASSES, '(b) CPSC2018', ax2),
    ]

    for dataset, classes, title, ax in datasets_info:
        # Load predictions
        res_path = os.path.join(PROJECT_ROOT, 'results', dataset, 'waveresfreq_seed42_results.json')
        res = load_json(res_path)

        # We need raw predictions - regenerate from model
        from src.experiments.run_baselines import DATASET_CLASSES
        DatasetClass, n_classes = DATASET_CLASSES[dataset]
        data_dir = os.path.join(PROJECT_ROOT, 'data', 'raw', dataset)
        test_ds = DatasetClass(data_dir, split='test')
        test_loader = torch.utils.data.DataLoader(test_ds, batch_size=64, shuffle=False)

        # Build model
        from src.models.waveresfreq import WaveResFreq
        model = WaveResFreq(n_leads=12, n_classes=n_classes, hidden_dim=96, n_blocks=6,
                            band_dim=32, band_blocks=4, dropout=0.2)
        # seed42 best.pt was saved before the suffix convention
        ckpt_candidates = [
            os.path.join(PROJECT_ROOT, 'results', dataset, f'waveresfreq_seed42_best.pt'),
            os.path.join(PROJECT_ROOT, 'results', dataset, 'waveresfreq_best.pt'),
        ]
        ckpt = next((p for p in ckpt_candidates if os.path.exists(p)), ckpt_candidates[-1])
        model.load_state_dict(torch.load(ckpt, weights_only=True, map_location='cpu'))
        model.eval()

        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                signal = batch['signal']
                labels = batch['label']
                bands = batch['bands']
                logits = _forward(model, signal, bands, 'waveresfreq')
                preds = torch.sigmoid(logits)
                all_preds.append(preds.numpy())
                all_labels.append(labels.numpy())

        y_true = np.concatenate(all_labels)
        y_score = np.concatenate(all_preds)

        from sklearn.metrics import roc_curve, auc
        roc_colors = ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F',
                      '#8491B4', '#91D1C2', '#B09C85', '#7E6148']

        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_true[:, i], y_score[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=roc_colors[i % len(roc_colors)],
                    linewidth=1.0, label=f'{cls} (AUC={roc_auc:.3f})')

        ax.plot([0, 1], [0, 1], 'k--', linewidth=0.4, alpha=0.5)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title, loc='left', fontweight='bold')
        ax.legend(fontsize=5.5, loc='lower right', ncol=1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal', adjustable='box')

    save(fig, 'fig4_roc_curves.pdf')
    plt.close(fig)


# ─── Figure 5: Ablation + efficiency composite ──────────────────────────────

def fig_ablation_efficiency():
    """(a) Ablation bar chart (b) Params-AUC bubble chart."""
    abl = load_ablation()
    eff = load_efficiency()
    ms = load_multiseed()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    fig.subplots_adjust(wspace=0.4)

    # (a) Ablation
    variants = ['full', 'no_bands', 'no_injection', 'no_progressive', 'no_adaptive']
    labels = ['Full Model', 'No Bands', 'No Injection', 'No Progressive', 'No Adaptive']
    ptbxl_aucs = [abl[f'{v}_ptbxl']['auc'] for v in variants]
    cpsc_aucs = [abl[f'{v}_cpsc2018']['auc'] for v in variants]

    x = np.arange(len(variants))
    w = 0.35
    bars1 = ax1.bar(x - w/2, ptbxl_aucs, w, label='PTB-XL', color='#E64B35', edgecolor='white', linewidth=0.5)
    bars2 = ax1.bar(x + w/2, cpsc_aucs, w, label='CPSC2018', color='#4DBBD5', edgecolor='white', linewidth=0.5)

    for bars in [bars1, bars2]:
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=4.5)

    ax1.set_ylabel('AUC')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha='right', fontsize=5.5)
    ax1.set_title('(a) Ablation Study', loc='left', fontweight='bold')
    ax1.legend(fontsize=5.5, loc='lower left')
    # Auto-scale y to fit both datasets
    all_auc_vals = ptbxl_aucs + cpsc_aucs
    ymin = min(all_auc_vals) - 0.015
    ymax = max(all_auc_vals) + 0.012
    ax1.set_ylim(ymin, ymax)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # (b) Efficiency bubble chart
    for m in MODELS:
        params = eff[m]['params'] / 1e6  # millions
        auc_val = ms['ptbxl'][m]['auc']['mean']
        latency = eff[m]['latency']['mean_ms']
        color = COLORS[m]

        ax2.scatter(params, auc_val, s=latency * 12, color=color, alpha=0.75,
                    edgecolors='#333333', linewidth=0.4, zorder=3)
        name_short = DISPLAY_NAMES[m]
        ax2.annotate(name_short, (params, auc_val), fontsize=4.5,
                     textcoords='offset points', xytext=(5, 3), ha='left')

    ax2.set_xlabel('Parameters (M)')
    ax2.set_ylabel('AUC (PTB-XL)')
    ax2.set_title('(b) Model Efficiency', loc='left', fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # Bubble legend
    for size_val, label in [(2, '2ms'), (6, '6ms'), (12, '12ms')]:
        ax2.scatter([], [], s=size_val * 12, color='#999999', alpha=0.5,
                    edgecolors='#333333', linewidth=0.4, label=label)
    ax2.legend(title='Latency', title_fontsize=5, fontsize=4.5, loc='lower right',
               labelspacing=0.5, handletextpad=0.5)

    save(fig, 'fig5_ablation_efficiency.pdf')
    plt.close(fig)


# ─── Figure 6: Interpretability ──────────────────────────────────────────────

def fig_interpretability():
    """(a) Band contribution heatmap (b) Per-class AUC radar/heatmap."""
    pc = load_per_class()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.0))
    fig.subplots_adjust(wspace=0.08, left=0.15, right=0.92, top=0.92, bottom=0.08)

    # Short names for heatmap (no "(Ours)" — indicated by color/bold in caption)
    heatmap_names = {
        'waveresfreq':   'WaveResFreq',
        'waveresnet_v2': 'WaveResNet',
        'mswaveresnet':  'MSWaveResNet',
        'wavelet_cnn':   'WaveletCNN',
        'resnet1d':      'ResNet1D',
        'bilstm':        'BiLSTM',
        'transformer':   'Transformer',
    }

    # (a) Per-class AUC comparison heatmap for PTB-XL
    classes = PTBXL_CLASSES
    selected = MODELS
    data = np.zeros((len(selected), len(classes)))
    for i, m in enumerate(selected):
        for j in range(len(classes)):
            key = f'auc_class_{j}'
            data[i, j] = pc['ptbxl'][m][key]['mean']

    im = ax1.imshow(data, cmap='RdYlBu_r', aspect='auto', vmin=0.5, vmax=1.0)
    ax1.set_xticks(range(len(classes)))
    ax1.set_xticklabels(classes, fontsize=6)
    ax1.set_yticks(range(len(selected)))
    ax1.set_yticklabels([heatmap_names[m] for m in selected], fontsize=6.5)
    ax1.set_title('(a) Per-Class AUC (PTB-XL)', loc='left', fontweight='bold')

    # Annotate cells
    for i in range(len(selected)):
        for j in range(len(classes)):
            ax1.text(j, i, f'{data[i, j]:.3f}', ha='center', va='center', fontsize=5,
                     color='white' if data[i, j] < 0.7 else 'black')

    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=5)

    # (b) CPSC2018 per-class AUC
    classes2 = CPSC_CLASSES
    data2 = np.zeros((len(selected), len(classes2)))
    for i, m in enumerate(selected):
        for j in range(len(classes2)):
            key = f'auc_class_{j}'
            data2[i, j] = pc['cpsc2018'][m][key]['mean']

    im2 = ax2.imshow(data2, cmap='RdYlBu_r', aspect='auto', vmin=0.5, vmax=1.0)
    ax2.set_xticks(range(len(classes2)))
    ax2.set_xticklabels(classes2, fontsize=5.5)
    ax2.set_yticks(range(len(selected)))
    ax2.set_yticklabels([])
    ax2.set_title('(b) Per-Class AUC (CPSC2018)', loc='left', fontweight='bold')

    for i in range(len(selected)):
        for j in range(len(classes2)):
            ax2.text(j, i, f'{data2[i, j]:.3f}', ha='center', va='center', fontsize=4.5,
                     color='white' if data2[i, j] > 0.96 else 'black')

    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.ax.tick_params(labelsize=5)

    save(fig, 'fig6_interpretability.pdf')
    plt.close(fig)


# ─── Figure 1 placeholder: Architecture diagram note ────────────────────────

def fig_architecture_note():
    """Architecture diagram should be hand-drawn. Create a labeled placeholder."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis('off')
    ax.text(5, 3.5, 'Fig. 1: Architecture Diagram', ha='center', fontsize=12, fontweight='bold')
    ax.text(5, 2.5, 'Create using draw.io / PowerPoint / Biorender\n'
            'Input → DWT → 3×ResNet Branches → Cross-Freq Attention → Head',
            ha='center', fontsize=8, color='#666666')

    # Simple flowchart sketch
    boxes = [
        (1, 1.2, 'Input\nECG'),
        (3, 1.2, 'DWT\nDecomp'),
        (5, 1.2, 'ResNet\nBranches'),
        (7, 1.2, 'Cross-Freq\nAttention'),
        (9, 1.2, 'Multi-Label\nHead'),
    ]
    for x, y, txt in boxes:
        rect = FancyBboxPatch((x - 0.6, y - 0.4), 1.2, 0.8,
                               boxstyle='round,pad=0.1', facecolor='#E8E8E8',
                               edgecolor='#333333', linewidth=0.5)
        ax.add_patch(rect)
        ax.text(x, y, txt, ha='center', va='center', fontsize=6)

    for i in range(4):
        ax.annotate('', xy=(boxes[i + 1][0] - 0.7, 1.2), xytext=(boxes[i][0] + 0.7, 1.2),
                    arrowprops=dict(arrowstyle='->', color='#333333', lw=0.8))

    save(fig, 'fig1_architecture_placeholder.pdf')
    plt.close(fig)


# ─── Save helper ─────────────────────────────────────────────────────────────

def save(fig, filename):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = os.path.join(FIGURE_DIR, filename)
    fig.savefig(path)
    # Also save PNG for quick preview
    png_path = path.replace('.pdf', '.png')
    fig.savefig(png_path)
    print(f"  Saved: {path}")
    print(f"         {png_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

FIGURE_FUNCS = {
    '1': fig_architecture_note,
    '2': fig_wavelet_decomposition,
    '3': fig_main_comparison,
    '4': fig_roc_curves,
    '5': fig_ablation_efficiency,
    '6': fig_interpretability,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fig', nargs='*', default=None,
                        help='Figure number(s) to generate (e.g. --fig 2 3 4). Default: all')
    args = parser.parse_args()

    figs = args.fig or list(FIGURE_FUNCS.keys())
    for f in figs:
        if f not in FIGURE_FUNCS:
            print(f"Unknown figure: {f}. Available: {list(FIGURE_FUNCS.keys())}")
            continue
        print(f"\nGenerating Fig. {f}...")
        try:
            FIGURE_FUNCS[f]()
        except Exception as e:
            print(f"  [ERROR] Fig. {f} failed: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nDone. Figures saved to {FIGURE_DIR}")


if __name__ == '__main__':
    main()
