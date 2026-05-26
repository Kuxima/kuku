"""Train and evaluate all models for comparison tables."""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.ptbxl_dataset import PTBXLDataset
from src.data.cpsc2018_dataset import CPSC2018Dataset
from src.utils.metrics import compute_metrics, find_optimal_threshold

DATASET_CLASSES = {
    'ptbxl': (PTBXLDataset, 5),
    'cpsc2018': (CPSC2018Dataset, 9),
}

# Models that require wavelet_bands input
WAVELET_MODELS = {'wavelet_cnn', 'mswaveresnet', 'waveresnet_v2', 'waveresfreq'}


def _forward(model, signal, bands, model_name):
    if model_name in WAVELET_MODELS:
        return model(signal, wavelet_bands=bands)
    return model(signal)


def _mixup_data(signal, labels, bands, alpha=0.2):
    """Apply Mixup augmentation to batch data."""
    if alpha <= 0:
        return signal, labels, bands, 1.0

    lam = np.random.beta(alpha, alpha)
    batch_size = signal.size(0)
    index = torch.randperm(batch_size, device=signal.device)

    mixed_signal = lam * signal + (1 - lam) * signal[index]
    mixed_labels = lam * labels + (1 - lam) * labels[index]
    mixed_bands = {
        k: lam * bands[k] + (1 - lam) * bands[k][index]
        for k in bands
    }

    return mixed_signal, mixed_labels, mixed_bands, lam


def train_model(model, train_loader, val_loader, test_loader, device, args):
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler('cuda')

    best_auc = 0
    patience_counter = 0
    history = []
    suffix = args.result_suffix
    best_path = os.path.join(args.save_dir, f'{args.model}{suffix}_best.pt')
    result_path = os.path.join(args.save_dir, f'{args.model}{suffix}_results.json')

    # SWA setup
    use_swa = args.swa
    if use_swa:
        from torch.optim.swa_utils import AveragedModel, SWALR
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=args.lr * 0.05)
        swa_start = max(1, args.epochs // 2)

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        t0 = time.perf_counter()
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            signal = batch['signal'].to(device)
            labels = batch['label'].to(device)
            bands = {k: v.to(device) for k, v in batch['bands'].items()}

            # Save original labels for metrics before any modification
            orig_labels = labels.clone()

            # Mixup
            if args.mixup > 0:
                signal, labels, bands, _ = _mixup_data(signal, labels, bands, alpha=args.mixup)

            # Label smoothing
            if args.label_smoothing > 0:
                labels = labels * (1 - args.label_smoothing) + 0.5 * args.label_smoothing

            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = _forward(model, signal, bands, args.model)
                loss = criterion(logits, labels) / args.accum_steps

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  [WARN] NaN/Inf loss at step {step+1}, skipping", flush=True)
                optimizer.zero_grad()
                continue

            scaler.scale(loss).backward()
            if (step + 1) % args.accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * args.accum_steps * signal.size(0)
            preds = torch.sigmoid(logits.float()).detach().cpu()
            preds = torch.nan_to_num(preds, nan=0.5)
            all_preds.append(preds)
            all_labels.append(orig_labels.detach().cpu())

        # SWA update
        if use_swa and epoch >= swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        train_loss = total_loss / len(train_loader.dataset)
        train_preds = torch.cat(all_preds)
        train_gt = torch.cat(all_labels)
        train_metrics = compute_metrics(train_gt.numpy(), train_preds.numpy())

        # Validate
        eval_model = swa_model if (use_swa and epoch >= swa_start) else model
        eval_model.eval()
        val_loss = 0
        val_preds, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                signal = batch['signal'].to(device)
                labels = batch['label'].to(device)
                bands = {k: v.to(device) for k, v in batch['bands'].items()}
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits = _forward(eval_model, signal, bands, args.model)
                    loss = criterion(logits, labels)
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    val_loss += loss.item() * signal.size(0)
                preds = torch.sigmoid(logits.float()).detach().cpu()
                val_preds.append(torch.nan_to_num(preds, nan=0.5))
                val_labels.append(labels.detach().cpu())

        val_loss /= len(val_loader.dataset)
        val_preds = torch.cat(val_preds)
        val_gt = torch.cat(val_labels)
        val_metrics = compute_metrics(val_gt.numpy(), val_preds.numpy())
        val_metrics['loss'] = val_loss

        elapsed = time.perf_counter() - t0
        epoch_info = {
            'epoch': epoch, 'time': elapsed,
            'train_loss': train_loss, 'train_auc': train_metrics['auc'],
            'val_loss': val_loss, 'val_auc': val_metrics['auc'],
            'val_f1': val_metrics['f1'], 'val_acc': val_metrics['accuracy'],
        }
        history.append(epoch_info)

        swa_tag = " [SWA]" if (use_swa and epoch >= swa_start) else ""
        print(
            f"Epoch {epoch:3d} ({elapsed:.0f}s){swa_tag} | "
            f"Train Loss: {train_loss:.4f} AUC: {train_metrics['auc']:.4f} | "
            f"Val Loss: {val_loss:.4f} AUC: {val_metrics['auc']:.4f} "
            f"F1: {val_metrics['f1']:.4f} Acc: {val_metrics['accuracy']:.4f}",
            flush=True,
        )

        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            torch.save(model.state_dict(), best_path)
            print(f"  -> New best AUC: {best_auc:.4f}", flush=True)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    # SWA was never activated (early stop before swa_start), skip BN update

    # Test evaluation with best model
    model.load_state_dict(torch.load(best_path, weights_only=True))
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            signal = batch['signal'].to(device)
            bands = {k: v.to(device) for k, v in batch['bands'].items()}
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = _forward(model, signal, bands, args.model)
            preds = torch.sigmoid(logits.float()).detach().cpu()
            test_preds.append(torch.nan_to_num(preds, nan=0.5))
            test_labels.append(batch['label'])

    test_preds = torch.cat(test_preds)
    test_gt = torch.cat(test_labels)
    test_metrics = compute_metrics(test_gt.numpy(), test_preds.numpy())

    # Optimal threshold results
    opt_thresholds, _ = find_optimal_threshold(test_gt.numpy(), test_preds.numpy())
    test_pred_np = test_preds.numpy()
    test_gt_np = test_gt.numpy()
    test_pred_opt = np.zeros_like(test_pred_np)
    for c in range(test_pred_np.shape[1]):
        test_pred_opt[:, c] = (test_pred_np[:, c] >= opt_thresholds[c]).astype(float)
    opt_metrics = compute_metrics(test_gt_np, test_pred_opt)

    print(f"\n=== {args.model} Test Results ===", flush=True)
    for k, v in test_metrics.items():
        if not k.startswith('auc_class'):
            print(f"  {k}: {v:.4f}", flush=True)
    print(f"  --- Optimal threshold ---", flush=True)
    for k in ['f1', 'accuracy', 'precision', 'recall']:
        print(f"  {k}: {opt_metrics[k]:.4f} (threshold=0.5: {test_metrics[k]:.4f})", flush=True)

    results = {
        'model': args.model,
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'opt_metrics': {k: float(v) for k, v in opt_metrics.items() if k != 'thresholds'},
        'opt_thresholds': opt_thresholds.tolist(),
        'best_val_auc': float(best_auc),
        'history': history,
        'n_params': sum(p.numel() for p in model.parameters()),
    }

    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=[
        'resnet1d', 'bilstm', 'transformer',
        'wavelet_cnn', 'mswaveresnet', 'waveresnet_v2',
        'waveresfreq',
    ])
    parser.add_argument('--dataset', default='ptbxl', choices=['ptbxl', 'cpsc2018'])
    parser.add_argument('--data_dir', default=None)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--accum_steps', type=int, default=1)
    parser.add_argument('--save_dir', default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden_dim', type=int, default=96)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--mixup', type=float, default=0.0, help='Mixup alpha (0=disabled)')
    parser.add_argument('--label_smoothing', type=float, default=0.0, help='Label smoothing factor')
    parser.add_argument('--swa', action='store_true', help='Enable SWA')
    parser.add_argument('--augment', action='store_true', help='Enable data augmentation')
    parser.add_argument('--result_suffix', default='', help='Suffix for result filenames (e.g. _seed123)')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    DatasetClass, n_classes = DATASET_CLASSES[args.dataset]
    if args.data_dir is None:
        args.data_dir = f'data/raw/{args.dataset}'
    if args.save_dir is None:
        args.save_dir = f'results/{args.dataset}'
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Model: {args.model}, Dataset: {args.dataset}, Device: {device}", flush=True)

    # Data
    train_ds = DatasetClass(args.data_dir, split='train', augment=args.augment)
    val_ds = DatasetClass(args.data_dir, split='val')
    test_ds = DatasetClass(args.data_dir, split='test')

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}", flush=True)

    # Build model
    if args.model == 'resnet1d':
        from src.models.baselines.resnet1d import ResNet1D
        model = ResNet1D(n_leads=12, n_classes=n_classes, hidden_dim=args.hidden_dim, n_blocks=8, dropout=args.dropout)
    elif args.model == 'bilstm':
        from src.models.baselines.bilstm import BiLSTMECG
        model = BiLSTMECG(n_leads=12, n_classes=n_classes, hidden_dim=128, n_layers=3, dropout=0.2)
    elif args.model == 'transformer':
        from src.models.baselines.transformer_ecg import TransformerECG
        model = TransformerECG(n_leads=12, n_classes=n_classes, d_model=128, n_heads=4, n_layers=4, dropout=0.2)
    elif args.model == 'wavelet_cnn':
        from src.models.baselines.wavelet_cnn import WaveletCNN
        model = WaveletCNN(n_leads=12, n_classes=n_classes, hidden_dim=96, dropout=0.2)
    elif args.model == 'mswaveresnet':
        from src.models.mswaveresnet import MSWaveResNet
        model = MSWaveResNet(
            n_leads=12, n_classes=n_classes,
            hidden_dim=args.hidden_dim, n_blocks=8,
            band_dim=args.hidden_dim // 4, band_blocks=2,
            dropout=args.dropout,
        )
    elif args.model == 'waveresnet_v2':
        from src.models.waveresnet_v2 import WaveResNetV2
        model = WaveResNetV2(
            n_leads=12, n_classes=n_classes,
            hidden_dim=args.hidden_dim, n_blocks=8,
            dropout=args.dropout,
        )
    elif args.model == 'waveresfreq':
        from src.models.waveresfreq import WaveResFreq
        model = WaveResFreq(
            n_leads=12, n_classes=n_classes,
            hidden_dim=args.hidden_dim, n_blocks=6,
            band_dim=args.hidden_dim // 3, band_blocks=4,
            dropout=args.dropout,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}", flush=True)

    results = train_model(model, train_loader, val_loader, test_loader, device, args)
    print(f"\nResults saved to {args.save_dir}/{args.model}_results.json", flush=True)


if __name__ == '__main__':
    main()
