"""Statistical significance tests: WaveResFreq vs each baseline.

Uses paired t-test and Wilcoxon signed-rank test on per-seed metrics.
Also computes bootstrap confidence intervals.
"""

import json
import os
import sys

import numpy as np
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

MODELS = ['waveresfreq', 'waveresnet_v2', 'mswaveresnet', 'wavelet_cnn', 'resnet1d', 'bilstm', 'transformer']
BASELINES = [m for m in MODELS if m != 'waveresfreq']
DATASETS = ['ptbxl', 'cpsc2018']
SEEDS = [42, 123, 456]
METRICS = ['auc', 'auprc', 'f1', 'accuracy']

MODEL_NAMES = {
    'waveresfreq': 'WaveResFreq',
    'waveresnet_v2': 'WaveResNetV2',
    'mswaveresnet': 'MSWaveResNet',
    'wavelet_cnn': 'WaveletCNN',
    'resnet1d': 'ResNet1D',
    'bilstm': 'BiLSTM',
    'transformer': 'Transformer',
}


def load_per_seed_metrics():
    data = {}
    for dataset in DATASETS:
        data[dataset] = {}
        for model in MODELS:
            vals = {m: [] for m in METRICS}
            for seed in SEEDS:
                path = os.path.join(PROJECT_ROOT, 'results', dataset, f'{model}_seed{seed}_results.json')
                if not os.path.exists(path):
                    continue
                with open(path) as f:
                    res = json.load(f)
                for m in METRICS:
                    v = res['test_metrics'].get(m)
                    if v is not None:
                        vals[m].append(v)
            data[dataset][model] = vals
    return data


def paired_ttest(ours, theirs):
    if len(ours) < 2 or len(theirs) < 2:
        return float('nan'), float('nan')
    ours = np.array(ours)
    theirs = np.array(theirs)
    diff = ours - theirs
    t_stat, p_val = stats.ttest_rel(ours, theirs)
    return float(t_stat), float(p_val)


def wilcoxon_test(ours, theirs):
    if len(ours) < 2:
        return float('nan'), float('nan')
    ours = np.array(ours)
    theirs = np.array(theirs)
    diff = ours - theirs
    if np.all(diff == 0):
        return float('nan'), 1.0
    try:
        stat, p_val = stats.wilcoxon(ours, theirs)
    except ValueError:
        return float('nan'), float('nan')
    return float(stat), float(p_val)


def bootstrap_ci(ours, theirs, n_bootstrap=10000, ci=0.95):
    ours = np.array(ours)
    theirs = np.array(theirs)
    n = len(ours)
    diffs = ours - theirs
    boot_means = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        boot_means.append(np.mean(diffs[idx]))
    alpha = (1 - ci) / 2
    lo = float(np.percentile(boot_means, alpha * 100))
    hi = float(np.percentile(boot_means, (1 - alpha) * 100))
    return lo, hi


def main():
    print("Loading per-seed results...")
    data = load_per_seed_metrics()

    results = {}
    for dataset in DATASETS:
        print(f"\n{'='*90}")
        print(f"Dataset: {dataset.upper()} — WaveResFreq vs Baselines")
        print(f"{'='*90}")

        header = (f"{'Baseline':<20} {'Metric':<10} "
                  f"{'Ours':>8} {'Theirs':>8} {'Δ':>8} "
                  f"{'t-stat':>8} {'p(t)':>10} "
                  f"{'W-stat':>8} {'p(W)':>10} "
                  f"{'95% CI':>20} {'Sig':>4}")
        print(header)
        print("-" * len(header))

        results[dataset] = {}
        for bl in BASELINES:
            results[dataset][bl] = {}
            for metric in METRICS:
                ours = data[dataset]['waveresfreq'][metric]
                theirs = data[dataset][bl][metric]
                if not ours or not theirs:
                    continue

                mean_ours = np.mean(ours)
                mean_theirs = np.mean(theirs)
                delta = mean_ours - mean_theirs

                t_stat, p_t = paired_ttest(ours, theirs)
                w_stat, p_w = wilcoxon_test(ours, theirs)
                ci_lo, ci_hi = bootstrap_ci(ours, theirs)

                sig = ""
                if not np.isnan(p_t):
                    if p_t < 0.001:
                        sig = "***"
                    elif p_t < 0.01:
                        sig = "**"
                    elif p_t < 0.05:
                        sig = "*"

                row = (f"{MODEL_NAMES[bl]:<20} {metric:<10} "
                       f"{mean_ours:>8.4f} {mean_theirs:>8.4f} {delta:>+8.4f} "
                       f"{t_stat:>8.3f} {p_t:>10.4f} "
                       f"{w_stat:>8.1f} {p_w:>10.4f} "
                       f"[{ci_lo:+.4f}, {ci_hi:+.4f}] {sig:>4}")
                print(row)

                results[dataset][bl][metric] = {
                    'mean_ours': mean_ours,
                    'mean_theirs': mean_theirs,
                    'delta': delta,
                    't_stat': t_stat,
                    'p_ttest': p_t,
                    'w_stat': w_stat,
                    'p_wilcoxon': p_w,
                    'ci_95': [ci_lo, ci_hi],
                    'significant_005': p_t < 0.05 if not np.isnan(p_t) else False,
                }

    # Save
    out_path = os.path.join(PROJECT_ROOT, 'results', 'significance_tests.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    # LaTeX table
    for dataset in DATASETS:
        print(f"\n% LaTeX significance table for {dataset.upper()}")
        print(r"\begin{table}[h]")
        print(r"\centering")
        print(r"\caption{Statistical significance of WaveResFreq improvements on " + dataset.upper() + r" (paired $t$-test, $\alpha=0.05$)}")
        print(r"\begin{tabular}{lccccc}")
        print(r"\toprule")
        print(r"Baseline & Metric & WaveResFreq & Baseline & $\Delta$ & $p$-value \\")
        print(r"\midrule")
        for bl in BASELINES:
            for metric in METRICS:
                d = results[dataset][bl].get(metric, {})
                if not d:
                    continue
                p = d.get('p_ttest', float('nan'))
                p_str = f"{p:.4f}" if not np.isnan(p) else "N/A"
                sig = ""
                if not np.isnan(p) and p < 0.001:
                    sig = "***"
                elif not np.isnan(p) and p < 0.01:
                    sig = "**"
                elif not np.isnan(p) and p < 0.05:
                    sig = "*"
                print(f"{MODEL_NAMES[bl]} & {metric.upper()} & "
                      f"{d['mean_ours']:.4f} & {d['mean_theirs']:.4f} & "
                      f"{d['delta']:+.4f} & {p_str}{sig} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")


if __name__ == '__main__':
    main()
