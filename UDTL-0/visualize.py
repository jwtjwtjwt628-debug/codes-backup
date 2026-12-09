#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
Visualization tools for Chapter 4 experiments.
Usage:
    python visualize.py --type tsne --checkpoint_dir ./results/main/iefg_cdan/xxx
    python visualize.py --type entropy --checkpoint_dir ./results/main/iefg_cdan/xxx
    python visualize.py --type confusion --checkpoint_dir ./results/main/iefg_cdan/xxx
    python visualize.py --type convergence --checkpoint_dir ./results/main/iefg_cdan/xxx
    python visualize.py --type sensitivity --results_dir ./results/sensitivity/temperature
"""

import argparse
import os
import glob
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import models
import datasets

rcParams['font.family'] = 'serif'
rcParams['font.size'] = 12
rcParams['axes.labelsize'] = 14
rcParams['axes.titlesize'] = 16


FAULT_LABELS = ['Normal', 'IR007', 'IR014', 'IR021',
                'B007', 'B014', 'B021',
                'OR007', 'OR014', 'OR021']


def load_model_and_extract_features(checkpoint_path, data_dir, transfer_task,
                                     model_name='cnn_features_1d', bottleneck_num=256,
                                     device='cuda'):
    """Load trained model and extract features + predictions for source & target."""
    Dataset = getattr(datasets, 'CWRU')
    num_classes = Dataset.num_classes

    ds = Dataset(data_dir, transfer_task, 'mean-std')
    _, source_val, _, target_val = ds.data_split(transfer_learning=True)

    model = getattr(models, model_name)(False)
    bottleneck = nn.Sequential(nn.Linear(model.output_num(), bottleneck_num),
                                nn.ReLU(inplace=True), nn.Dropout())
    classifier = nn.Linear(bottleneck_num, num_classes)
    model_all = nn.Sequential(model, bottleneck, classifier)

    state_dict = torch.load(checkpoint_path, map_location=device)
    model_all.load_state_dict(state_dict)
    model_all.to(device)
    model_all.eval()

    def extract(dataset):
        loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)
        all_feats, all_preds, all_labels = [], [], []
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(device)
                feat = model(inputs)
                feat = bottleneck(feat)
                out = classifier(feat)
                all_feats.append(feat.cpu().numpy())
                all_preds.append(out.argmax(dim=1).cpu().numpy())
                all_labels.append(labels.numpy())
        return np.concatenate(all_feats), np.concatenate(all_preds), np.concatenate(all_labels)

    src_feats, src_preds, src_labels = extract(source_val)
    tgt_feats, tgt_preds, tgt_labels = extract(target_val)
    return src_feats, src_preds, src_labels, tgt_feats, tgt_preds, tgt_labels


# ======================================================================
# t-SNE Feature Visualization
# ======================================================================
def plot_tsne(src_feats, src_labels, tgt_feats, tgt_labels, save_path, title=''):
    all_feats = np.concatenate([src_feats, tgt_feats])
    n_src = len(src_feats)

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    embedded = tsne.fit_transform(all_feats)

    src_emb = embedded[:n_src]
    tgt_emb = embedded[n_src:]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: colored by domain
    axes[0].scatter(src_emb[:, 0], src_emb[:, 1], c='red', marker='x', alpha=0.5, s=15, label='Source')
    axes[0].scatter(tgt_emb[:, 0], tgt_emb[:, 1], c='blue', marker='o', alpha=0.5, s=15, label='Target')
    axes[0].set_title(f'{title} - Domain View')
    axes[0].legend(fontsize=12)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    # Right: colored by class
    cmap = plt.cm.get_cmap('tab10', 10)
    for c in range(10):
        mask_s = src_labels == c
        mask_t = tgt_labels == c
        axes[1].scatter(src_emb[mask_s, 0], src_emb[mask_s, 1],
                        c=[cmap(c)], marker='x', alpha=0.5, s=15)
        axes[1].scatter(tgt_emb[mask_t, 0], tgt_emb[mask_t, 1],
                        c=[cmap(c)], marker='o', alpha=0.5, s=15,
                        label=FAULT_LABELS[c])
    axes[1].set_title(f'{title} - Class View')
    axes[1].legend(fontsize=8, ncol=2, loc='upper right')
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved t-SNE: {save_path}")


# ======================================================================
# Entropy Distribution Visualization
# ======================================================================
def plot_entropy_distribution(history_path, save_path):
    """Plot target domain entropy distribution at different training stages."""
    data = np.load(history_path, allow_pickle=True)
    entropy_means = data['entropy_mean']
    alpha_schedule = data['alpha_schedule']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Entropy over epochs
    epochs = range(len(entropy_means))
    ax1.plot(epochs, entropy_means, 'b-', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Mean Target Entropy')
    ax1.set_title('Target Domain Entropy During Training')
    ax1.grid(True, alpha=0.3)

    # Alpha schedule
    epochs_alpha = range(len(alpha_schedule))
    ax2.plot(epochs_alpha, alpha_schedule, 'r-', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Curriculum α')
    ax2.set_title('Curriculum Gating Schedule (Global → Fine-grained)')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved entropy distribution: {save_path}")


# ======================================================================
# Confusion Matrix
# ======================================================================
def plot_confusion_matrix(tgt_preds, tgt_labels, save_path, title=''):
    cm = confusion_matrix(tgt_labels, tgt_preds, labels=range(10))
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=FAULT_LABELS)
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title(title)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix: {save_path}")


# ======================================================================
# Convergence Curves
# ======================================================================
def plot_convergence(history_path, save_path):
    """Plot training loss, source acc, target acc over epochs."""
    data = np.load(history_path, allow_pickle=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    if 'train_loss' in data:
        axes[0].plot(data['train_loss'], 'b-', linewidth=1.5)
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True, alpha=0.3)

    if 'source_acc' in data:
        axes[1].plot(data['source_acc'], 'g-', linewidth=1.5, label='Source')
        if 'target_acc' in data:
            axes[1].plot(data['target_acc'], 'r-', linewidth=1.5, label='Target')
        axes[1].set_title('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    if 'alpha_schedule' in data:
        axes[2].plot(data['alpha_schedule'], 'm-', linewidth=1.5)
        axes[2].set_title('Curriculum α')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('α')
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved convergence: {save_path}")


# ======================================================================
# Parameter Sensitivity Plots
# ======================================================================
def plot_sensitivity(results_dir, param_name, param_values, save_path):
    """Parse best accuracy from each sub-directory and plot sensitivity curve."""
    accs = []
    for val in param_values:
        subdirs = glob.glob(os.path.join(results_dir, f'*{val}*', '**', '*.pth'), recursive=True)
        if subdirs:
            best_acc = max(float(os.path.basename(f).split('-')[1]) for f in subdirs)
            accs.append(best_acc)
        else:
            accs.append(0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(param_values)), accs, 'bo-', markersize=8, linewidth=2)
    ax.set_xticks(range(len(param_values)))
    ax.set_xticklabels([str(v) for v in param_values])
    ax.set_xlabel(param_name)
    ax.set_ylabel('Best Target Accuracy (%)')
    ax.set_title(f'Sensitivity Analysis: {param_name}')
    ax.grid(True, alpha=0.3)

    for i, acc in enumerate(accs):
        ax.annotate(f'{acc*100:.1f}%', (i, acc), textcoords="offset points",
                    xytext=(0, 10), ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved sensitivity: {save_path}")


# ======================================================================
# Multi-method t-SNE comparison (4 subplots)
# ======================================================================
def plot_tsne_comparison(checkpoints, methods, data_dir, transfer_task, save_path):
    """Side-by-side t-SNE for multiple methods."""
    n = len(methods)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for i, (ckpt, method_name) in enumerate(zip(checkpoints, methods)):
        src_f, _, src_l, tgt_f, _, tgt_l = load_model_and_extract_features(
            ckpt, data_dir, transfer_task)

        all_feats = np.concatenate([src_f, tgt_f])
        tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
        embedded = tsne.fit_transform(all_feats)
        n_src = len(src_f)

        cmap = plt.cm.get_cmap('tab10', 10)
        for c in range(10):
            mask_s = src_l == c
            mask_t = tgt_l == c
            axes[i].scatter(embedded[:n_src][mask_s, 0], embedded[:n_src][mask_s, 1],
                           c=[cmap(c)], marker='x', alpha=0.4, s=10)
            axes[i].scatter(embedded[n_src:][mask_t, 0], embedded[n_src:][mask_t, 1],
                           c=[cmap(c)], marker='o', alpha=0.4, s=10)

        axes[i].set_title(method_name, fontsize=14)
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved t-SNE comparison: {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--type', type=str, required=True,
                        choices=['tsne', 'entropy', 'confusion', 'convergence', 'sensitivity'])
    parser.add_argument('--checkpoint_dir', type=str, default='')
    parser.add_argument('--checkpoint_path', type=str, default='')
    parser.add_argument('--data_dir', type=str, default='./data/CWRU')
    parser.add_argument('--transfer_task', type=str, default='[[3],[0]]')
    parser.add_argument('--results_dir', type=str, default='')
    parser.add_argument('--output_dir', type=str, default='./figures')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.type == 'tsne':
        ckpt = args.checkpoint_path
        if not ckpt and args.checkpoint_dir:
            ckpts = glob.glob(os.path.join(args.checkpoint_dir, '*best_model.pth'))
            ckpt = max(ckpts, key=lambda f: float(os.path.basename(f).split('-')[1])) if ckpts else None
        if ckpt:
            task = eval(args.transfer_task)
            s, _, sl, t, tp, tl = load_model_and_extract_features(
                ckpt, args.data_dir, task, device=device)
            plot_tsne(s, sl, t, tl,
                      os.path.join(args.output_dir, 'tsne.png'),
                      title=f'Task: {args.transfer_task}')

    elif args.type == 'entropy':
        hist = os.path.join(args.checkpoint_dir, 'training_history.npz')
        if os.path.exists(hist):
            plot_entropy_distribution(hist, os.path.join(args.output_dir, 'entropy_dist.png'))

    elif args.type == 'confusion':
        ckpt = args.checkpoint_path
        if not ckpt and args.checkpoint_dir:
            ckpts = glob.glob(os.path.join(args.checkpoint_dir, '*best_model.pth'))
            ckpt = max(ckpts, key=lambda f: float(os.path.basename(f).split('-')[1])) if ckpts else None
        if ckpt:
            task = eval(args.transfer_task)
            _, _, _, _, tp, tl = load_model_and_extract_features(
                ckpt, args.data_dir, task, device=device)
            plot_confusion_matrix(tp, tl,
                                  os.path.join(args.output_dir, 'confusion.png'),
                                  title=f'Task: {args.transfer_task}')

    elif args.type == 'convergence':
        hist = os.path.join(args.checkpoint_dir, 'training_history.npz')
        if os.path.exists(hist):
            plot_convergence(hist, os.path.join(args.output_dir, 'convergence.png'))

    elif args.type == 'sensitivity':
        if args.results_dir:
            plot_sensitivity(args.results_dir, 'Parameter', [],
                             os.path.join(args.output_dir, 'sensitivity.png'))
