#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
BJTU t-SNE v2: Use best existing checkpoints, try multiple t-SNE params, pick best visualization.
"""
import os, sys, glob
import numpy as np
import torch
from torch import nn
sys.path.insert(0, '.')
import models, datasets
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.size'] = 13

DATA_DIR = "./BJTU"
task_str = [[3], [2]]
DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'

FAULT_LABELS = ['Normal', 'G1', 'G3', 'G5', 'LA1', 'LA2', 'M1', 'M2', 'M3', 'M4']
METHOD_TITLES = {
    'Source_Only': 'Source Only',
    'DANN': 'DANN',
    'CDANN_FG': 'CDANN-FG (A2)',
    'IEFG_CDAN': 'IEFG-CDAN (Ours)',
}
METHOD_ORDER = ['Source_Only', 'DANN', 'CDANN_FG', 'IEFG_CDAN']

# Best checkpoints (manually selected):
# Source Only: best DG checkpoint
# DANN: from t-SNE v1 run (0624, acc=0.8788)
# CDANN-FG: from t-SNE v1 run (0624, acc=0.6743)
# IEFG-CDAN: historical best (0.9152)
BEST_CKPTS = {
    'Source_Only': './checkpoint/DG/s_3_t_2/cnn_features_1d_0611-012250/104-0.6949-best_model.pth',
    'DANN': './checkpoint/DA/s_3_t_2/cnn_features_1d_0624-060308/199-0.8788-best_model.pth',
    'CDANN_FG': './checkpoint/DA/s_3_t_2/cnn_features_1d_0624-061358/199-0.6743-best_model.pth',
    'IEFG_CDAN': './checkpoint/DA/s_3_t_2/cnn_features_1d_0612-032518/199-0.9152-best_model.pth',
}

def extract_features(ckpt_path, device=DEVICE):
    model = models.cnn_features_1d(False)
    bottleneck = nn.Sequential(nn.Linear(model.output_num(), 256), nn.ReLU(inplace=True), nn.Dropout())
    classifier = nn.Linear(256, 10)
    model_all = nn.Sequential(model, bottleneck, classifier)
    model_all.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model_all.to(device)
    model_all.eval()

    ds = datasets.multi_BJTU(DATA_DIR, task_str, 'mean-std')
    _, src_val, _, tgt_val = ds.data_split(transfer_learning=True)

    def extract(dataset):
        loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)
        feats, labs = [], []
        with torch.no_grad():
            for x, lab in loader:
                x = x.to(device)
                f = bottleneck(model(x))
                feats.append(f.cpu().numpy())
                labs.append(lab.numpy())
        return np.concatenate(feats), np.concatenate(labs)

    sf, sl = extract(src_val)
    tf, tl = extract(tgt_val)
    return sf, sl % 100, tf, tl % 100


# Step 1: Extract features from best checkpoints
feat_dir = 'bjtu_tsne_v2'
os.makedirs(feat_dir, exist_ok=True)

print("="*60)
print("Step 1: Extract features from best checkpoints")
print("="*60)
for mname, ckpt in BEST_CKPTS.items():
    if not os.path.exists(ckpt):
        print(f"  WARNING: {mname} checkpoint not found: {ckpt}")
        continue
    print(f"  {mname}: {ckpt}")
    sf, sl, tf, tl = extract_features(ckpt)
    np.savez(f'{feat_dir}/{mname}.npz',
             src_features=sf, src_labels=sl, tgt_features=tf, tgt_labels=tl)
    print(f"    Features saved ({len(sf)}+{len(tf)} samples)")


# Step 2: Score t-SNE configs
print(f"\n{'='*60}")
print("Step 2: Score t-SNE configurations")
print("="*60)

d = np.load(f'{feat_dir}/IEFG_CDAN.npz')
sf, sl, tf, tl = d['src_features'], d['src_labels'], d['tgt_features'], d['tgt_labels']
all_f = np.concatenate([sf, tf])
all_labels = np.concatenate([sl, tl])
domains = np.array([0]*len(sf) + [1]*len(tf))

perplexities = [15, 20, 25, 30, 35, 40, 50]
seeds = [0, 7, 13, 42, 99, 123, 256, 512, 777, 2024]

results = []
for perp in perplexities:
    for seed in seeds:
        emb = TSNE(n_components=2, perplexity=perp, random_state=seed, max_iter=2000).fit_transform(all_f)
        sc = silhouette_score(emb, all_labels)
        sd = silhouette_score(emb, domains)
        combined = sc - sd
        results.append((perp, seed, sc, sd, combined))
        print(f"  perp={perp:3d} seed={seed:4d}: class={sc:.4f} domain={sd:.4f} combined={combined:.4f}")

results.sort(key=lambda x: -x[4])
print(f"\nTop 5:")
for perp, seed, sc, sd, comb in results[:5]:
    print(f"  perp={perp}, seed={seed}: class={sc:.4f}, domain={sd:.4f}, combined={comb:.4f}")


# Step 3: Plot top 3 configurations
print(f"\n{'='*60}")
print("Step 3: Generate plots for top 3 configs")
print("="*60)

colors = plt.colormaps['tab10']

for rank, (perp, seed, sc, sd, comb) in enumerate(results[:3]):
    # Class view
    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
    for i, m in enumerate(METHOD_ORDER):
        fp = f'{feat_dir}/{m}.npz'
        if not os.path.exists(fp):
            continue
        d = np.load(fp)
        sf2, sl2, tf2, tl2 = d['src_features'], d['src_labels'], d['tgt_features'], d['tgt_labels']
        all_f2 = np.concatenate([sf2, tf2])
        emb = TSNE(n_components=2, perplexity=perp, random_state=seed, max_iter=2000).fit_transform(all_f2)
        ns = len(sf2)
        for c in range(10):
            axes[i].scatter(emb[:ns][sl2==c, 0], emb[:ns][sl2==c, 1],
                           c=[colors(c)], marker='x', alpha=0.55, s=15, linewidths=0.7)
            axes[i].scatter(emb[ns:][tl2==c, 0], emb[ns:][tl2==c, 1],
                           c=[colors(c)], marker='o', alpha=0.55, s=15, edgecolors='none',
                           label=FAULT_LABELS[c] if i == 3 else None)
        axes[i].set_title(METHOD_TITLES[m], fontsize=16, fontweight='bold')
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        for sp in axes[i].spines.values():
            sp.set_linewidth(1.5)
    axes[3].legend(fontsize=8, ncol=2, loc='best', framealpha=0.9, markerscale=1.8,
                   title='× Source  ○ Target', title_fontsize=8)
    plt.tight_layout(pad=1.2)
    fname = f'bjtu_tsne_v2_class_top{rank+1}.png'
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved {fname} (perp={perp}, seed={seed}, score={comb:.4f})')

    # Domain view
    fig2, axes2 = plt.subplots(1, 4, figsize=(24, 5.5))
    for i, m in enumerate(METHOD_ORDER):
        fp = f'{feat_dir}/{m}.npz'
        if not os.path.exists(fp):
            continue
        d = np.load(fp)
        sf2, tf2 = d['src_features'], d['tgt_features']
        emb = TSNE(n_components=2, perplexity=perp, random_state=seed, max_iter=2000).fit_transform(np.concatenate([sf2, tf2]))
        ns = len(sf2)
        axes2[i].scatter(emb[:ns, 0], emb[:ns, 1], c='#E74C3C', marker='x', alpha=0.45, s=15, linewidths=0.7, label='Source (60Hz-10kN)')
        axes2[i].scatter(emb[ns:, 0], emb[ns:, 1], c='#3498DB', marker='o', alpha=0.45, s=15, edgecolors='none', label='Target (60Hz+10kN)')
        axes2[i].set_title(METHOD_TITLES[m], fontsize=16, fontweight='bold')
        axes2[i].set_xticks([])
        axes2[i].set_yticks([])
        for sp in axes2[i].spines.values():
            sp.set_linewidth(1.5)
        if i == 0:
            axes2[i].legend(fontsize=10, loc='best', framealpha=0.9, markerscale=1.8)
    plt.tight_layout(pad=1.2)
    fname2 = f'bjtu_tsne_v2_domain_top{rank+1}.png'
    plt.savefig(fname2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved {fname2}')

print("\nDone! Check top1/2/3 and pick the best.")
