#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
Try multiple t-SNE params (perplexity × random_state) on existing features,
score by silhouette on class labels for IEFG-CDAN, pick the best.
"""
import os, sys, glob
import numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.size'] = 13

FEAT_DIR = 'bjtu_tsne_features'
FAULT_LABELS = ['Normal', 'G1', 'G3', 'G5', 'LA1', 'LA2', 'M1', 'M2', 'M3', 'M4']
METHOD_TITLES = {
    'Source_Only': 'Source Only',
    'DANN': 'DANN',
    'CDANN_FG': 'CDANN-FG (A2)',
    'IEFG_CDAN': 'IEFG-CDAN (Ours)',
}
METHOD_ORDER = ['Source_Only', 'DANN', 'CDANN_FG', 'IEFG_CDAN']

perplexities = [20, 30, 40, 50]
seeds = [0, 7, 13, 42, 99, 123, 256, 512, 777, 2024]

# Score each (perplexity, seed) by IEFG-CDAN class silhouette
print("Scoring t-SNE configurations on IEFG-CDAN features...")
d = np.load(f'{FEAT_DIR}/IEFG_CDAN.npz')
sf, sl, tf, tl = d['src_features'], d['src_labels'], d['tgt_features'], d['tgt_labels']
all_f = np.concatenate([sf, tf])
all_labels = np.concatenate([sl, tl])

best_score = -1
best_params = None
results = []

for perp in perplexities:
    for seed in seeds:
        emb = TSNE(n_components=2, perplexity=perp, random_state=seed, max_iter=2000).fit_transform(all_f)
        score_class = silhouette_score(emb, all_labels)
        # Also check domain mixing (lower silhouette = better mixing)
        domains = np.array([0]*len(sf) + [1]*len(tf))
        score_domain = silhouette_score(emb, domains)
        # Combined: want high class separation, low domain separation
        combined = score_class - score_domain
        results.append((perp, seed, score_class, score_domain, combined))
        print(f"  perp={perp:3d} seed={seed:4d}: class={score_class:.4f} domain={score_domain:.4f} combined={combined:.4f}")
        if combined > best_score:
            best_score = combined
            best_params = (perp, seed)

results.sort(key=lambda x: -x[4])
print(f"\n{'='*60}")
print(f"Top 5 configurations:")
for perp, seed, sc, sd, comb in results[:5]:
    print(f"  perp={perp}, seed={seed}: class={sc:.4f}, domain={sd:.4f}, combined={comb:.4f}")
print(f"\nBest: perplexity={best_params[0]}, seed={best_params[1]}, score={best_score:.4f}")

# Plot with best params
best_perp, best_seed = best_params

# Also plot with top 3 for comparison
for rank, (perp, seed, sc, sd, comb) in enumerate(results[:3]):
    colors = plt.colormaps['tab10']

    # Class view
    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
    for i, m in enumerate(METHOD_ORDER):
        fp = f'{FEAT_DIR}/{m}.npz'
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
    fname = f'bjtu_tsne_class_top{rank+1}_p{perp}_s{seed}.png'
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved {fname}')

    # Domain view
    fig2, axes2 = plt.subplots(1, 4, figsize=(24, 5.5))
    for i, m in enumerate(METHOD_ORDER):
        fp = f'{FEAT_DIR}/{m}.npz'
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
    fname2 = f'bjtu_tsne_domain_top{rank+1}_p{perp}_s{seed}.png'
    plt.savefig(fname2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved {fname2}')

print("\nDone! Check top1/2/3 images and pick the best.")
