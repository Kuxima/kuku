"""Train a single ablation variant of WaveResFreq."""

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

from src.models.waveresfreq import WaveResFreq
from src.data.ptbxl_dataset import PTBXLDataset
from src.data.cpsc2018_dataset import CPSC2018Dataset
from src.utils.metrics import compute_metrics, find_optimal_threshold

DATASET_CLASSES = {
    'ptbxl': (PTBXLDataset, 5),
    'cpsc2018': (CPSC2018Dataset, 9),
}


def train_model(model, train_loader, val_loader, test_loader, device, args):
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler('cuda')

    best_auc = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        t0 = time.perf_counter()
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            signal = batch['signal'].to(device)
            labels = batch['label'].to(device)
            bands = {k: v.to(device) for k, v in batch['bands'].items()}

            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = model(signal, wavelet_bands=bands)
                loss = criterion(logits, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad()
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            total_loss += loss.item() * signal.size(0)
            all_preds.append(torch.sigmoid(logits.float()).detach().cpu())
            all_labels.append(labels.detach().cpu())

        scheduler.step()
        train_loss = total_loss / len(train_loader.dataset)
        train_preds = torch.cat(all_preds)
        train_gt = torch.cat(all_labels)

        # Validate
        model.eval()
        val_loss = 0
        val_preds, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                signal = batch['signal'].to(device)
                labels = batch['label'].to(device)
                bands = {k: v.to(device) for k, v in batch['bands'].items()}
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits = model(signal, wavelet_bands=bands)
                    loss = criterion(logits, labels)
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    val_loss += loss.item() * signal.size(0)
                val_preds.append(torch.sigmoid(logits.float()).detach().cpu())
                val_labels.append(labels.detach().cpu())

        val_loss /= len(val_loader.dataset)
        val_preds = torch.cat(val_preds)
        val_gt = torch.cat(val_labels)
        val_metrics = compute_metrics(val_gt.numpy(), val_preds.numpy())

        elapsed = time.perf_counter() - t0
        print(
            f"Epoch {epoch:3d} ({elapsed:.0f}s) | "
            f"Train Loss: {train_loss:.4f} AUC: {compute_metrics(train_gt.numpy(), train_preds.numpy())['auc']:.4f} | "
            f"Val Loss: {val_loss:.4f} AUC: {val_metrics['auc']:.4f} "
            f"F1: {val_metrics['f1']:.4f} Acc: {val_metrics['accuracy']:.4f}",
            flush=True,
        )

        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            torch.save(model.state_dict(), os.path.join(args.save_dir, f'ablation_{args.model_name}_best.pt'))
            print(f"  -> New best AUC: {best_auc:.4f}", flush=True)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    # Test evaluation
    model.load_state_dict(torch.load(
        os.path.join(args.save_dir, f'ablation_{args.model_name}_best.pt'), weights_only=True))
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            signal = batch['signal'].to(device)
            bands = {k: v.to(device) for k, v in batch['bands'].items()}
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = model(signal, wavelet_bands=bands)
            test_preds.append(torch.sigmoid(logits.float()).detach().cpu())
            test_labels.append(batch['label'])

    test_preds = torch.cat(test_preds)
    test_gt = torch.cat(test_labels)
    test_metrics = compute_metrics(test_gt.numpy(), test_preds.numpy())

    # Optimal threshold
    opt_thresholds, _ = find_optimal_threshold(test_gt.numpy(), test_preds.numpy())
    test_pred_opt = np.zeros_like(test_preds.numpy())
    for c in range(test_preds.shape[1]):
        test_pred_opt[:, c] = (test_preds.numpy()[:, c] >= opt_thresholds[c]).astype(float)
    opt_metrics = compute_metrics(test_gt.numpy(), test_pred_opt)

    print(f"\n=== {args.model_name} Test Results ===", flush=True)
    for k, v in test_metrics.items():
        if not k.startswith('auc_class'):
            print(f"  {k}: {v:.4f}", flush=True)

    results = {
        'model_name': args.model_name,
        'dataset': args.dataset,
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'opt_metrics': {k: float(v) for k, v in opt_metrics.items() if k != 'thresholds'},
        'opt_thresholds': opt_thresholds.tolist(),
        'best_val_auc': float(best_auc),
        'n_params': sum(p.numel() for p in model.parameters()),
    }

    out_path = os.path.join(args.save_dir, f'ablation_{args.model_name}_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    return results


def str2bool(v):
    return v.lower() in ('true', '1', 'yes')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', required=True)
    parser.add_argument('--dataset', required=True, choices=['ptbxl', 'cpsc2018'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--save_dir', default=None)
    parser.add_argument('--hidden_dim', type=int, default=96)
    parser.add_argument('--use_bands', type=str2bool, default=True)
    parser.add_argument('--use_injection', type=str2bool, default=True)
    parser.add_argument('--progressive', type=str2bool, default=True)
    parser.add_argument('--adaptive_kernels', type=str2bool, default=True)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    DatasetClass, n_classes = DATASET_CLASSES[args.dataset]
    data_dir = f'data/raw/{args.dataset}'
    if args.save_dir is None:
        args.save_dir = f'results/{args.dataset}'
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Ablation: {args.model_name}, Dataset: {args.dataset}, Device: {device}", flush=True)

    train_ds = DatasetClass(data_dir, split='train')
    val_ds = DatasetClass(data_dir, split='val')
    test_ds = DatasetClass(data_dir, split='test')

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}", flush=True)

    model = WaveResFreq(
        n_leads=12, n_classes=n_classes, hidden_dim=args.hidden_dim, n_blocks=6,
        band_dim=args.hidden_dim // 3, band_blocks=4, dropout=0.2,
        use_bands=args.use_bands, use_injection=args.use_injection,
        progressive=args.progressive, adaptive_kernels=args.adaptive_kernels,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}", flush=True)

    train_model(model, train_loader, val_loader, test_loader, device, args)


if __name__ == '__main__':
    main()
