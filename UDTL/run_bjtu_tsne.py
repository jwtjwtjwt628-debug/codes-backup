#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
BJTU t-SNE: train Source Only / DANN / CDANN-FG / IEFG-CDAN on task 3->2,
extract features, plot t-SNE class+domain views.
"""
import os, sys, re, glob
import numpy as np
import torch
from torch import nn
sys.path.insert(0, '.')
import models, datasets

DATA_DIR = "./BJTU"
BATCH_SIZE = 64
PYTHON = sys.executable
BASE = (f"{PYTHON} train_advanced.py --data_name multi_BJTU --data_dir {DATA_DIR} "
        f"--batch_size {BATCH_SIZE} --print_step 999 --cuda_device 1 ")

task_str = [[3], [2]]

CONFIGS = {
    "Source_Only": "--method DG --max_epoch 200",
    "DANN": "--method DA --domain_adversarial True --adversarial_loss DA --max_epoch 200",
    "CDANN_FG": ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                 "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
                 "--tau_high 1.0 --tau_low 0.0 --entropy_temperature 2.0 --max_epoch 200"),
    "IEFG_CDAN": ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                  "--warmup_epoch 150 --ramp_epoch 60 --lam_entropy 0.0 "
                  "--tau_high 0.9 --tau_low 0.5 --entropy_temperature 2.0 --max_epoch 200"),
}

FAULT_LABELS = ['Normal', 'G1', 'G3', 'G5', 'LA1', 'LA2', 'M1', 'M2', 'M3', 'M4']
METHOD_TITLES = {
    'Source_Only': 'Source Only',
    'DANN': 'DANN',
    'CDANN_FG': 'CDANN-FG (A2)',
    'IEFG_CDAN': 'IEFG-CDAN (Ours)',
}
METHOD_ORDER = ['Source_Only', 'DANN', 'CDANN_FG', 'IEFG_CDAN']

import subprocess
def run_cmd(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = ""
    while True:
        c = p.stdout.read(1)
        if not c and p.poll() is not None:
            break
        out += c
    return out

def extract_features(ckpt_path, device='cuda:1'):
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

def plot_all(feat_dir, out_prefix):
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    rcParams['font.size'] = 13

    colors = plt.colormaps['tab10']

    # Figure 1: Class view (4 subplots)
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    for i, m in enumerate(METHOD_ORDER):
        fp = f'{feat_dir}/{m}.npz'
        if not os.path.exists(fp):
            continue
        d = np.load(fp)
        sf, sl, tf, tl = d['src_features'], d['src_labels'], d['tgt_features'], d['tgt_labels']
        all_f = np.concatenate([sf, tf])
        emb = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=2000).fit_transform(all_f)
        ns = len(sf)
        for c in range(10):
            axes[i].scatter(emb[:ns][sl==c, 0], emb[:ns][sl==c, 1],
                           c=[colors(c)], marker='x', alpha=0.6, s=18, linewidths=0.8)
            axes[i].scatter(emb[ns:][tl==c, 0], emb[ns:][tl==c, 1],
                           c=[colors(c)], marker='o', alpha=0.6, s=18, edgecolors='none',
                           label=FAULT_LABELS[c] if i == 3 else None)
        axes[i].set_title(METHOD_TITLES[m], fontsize=15, fontweight='bold')
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        for sp in axes[i].spines.values():
            sp.set_linewidth(1.5)
    axes[3].legend(fontsize=7, ncol=2, loc='best', framealpha=0.9, markerscale=1.5)
    plt.tight_layout(pad=1.0)
    plt.savefig(f'{out_prefix}_class.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved {out_prefix}_class.png')

    # Figure 2: Domain view (4 subplots)
    fig2, axes2 = plt.subplots(1, 4, figsize=(22, 5))
    for i, m in enumerate(METHOD_ORDER):
        fp = f'{feat_dir}/{m}.npz'
        if not os.path.exists(fp):
            continue
        d = np.load(fp)
        sf, tf = d['src_features'], d['tgt_features']
        emb = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=2000).fit_transform(np.concatenate([sf, tf]))
        ns = len(sf)
        axes2[i].scatter(emb[:ns, 0], emb[:ns, 1], c='#E74C3C', marker='x', alpha=0.5, s=18, linewidths=0.8, label='Source (60Hz-10kN)')
        axes2[i].scatter(emb[ns:, 0], emb[ns:, 1], c='#3498DB', marker='o', alpha=0.5, s=18, edgecolors='none', label='Target (60Hz+10kN)')
        axes2[i].set_title(METHOD_TITLES[m], fontsize=15, fontweight='bold')
        axes2[i].set_xticks([])
        axes2[i].set_yticks([])
        for sp in axes2[i].spines.values():
            sp.set_linewidth(1.5)
        if i == 0:
            axes2[i].legend(fontsize=10, loc='best', framealpha=0.9, markerscale=1.5)
    plt.tight_layout(pad=1.0)
    plt.savefig(f'{out_prefix}_domain.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved {out_prefix}_domain.png')

    # Figure 3: Detail view (2x2)
    fig3, axes3 = plt.subplots(2, 2, figsize=(12, 11))
    axes3 = axes3.flatten()
    for i, m in enumerate(METHOD_ORDER):
        fp = f'{feat_dir}/{m}.npz'
        if not os.path.exists(fp):
            continue
        d = np.load(fp)
        sf, sl, tf, tl = d['src_features'], d['src_labels'], d['tgt_features'], d['tgt_labels']
        emb = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=2000).fit_transform(np.concatenate([sf, tf]))
        ns = len(sf)
        for c in range(10):
            axes3[i].scatter(emb[:ns][sl==c, 0], emb[:ns][sl==c, 1],
                            c=[colors(c)], marker='x', alpha=0.6, s=25, linewidths=0.8)
            axes3[i].scatter(emb[ns:][tl==c, 0], emb[ns:][tl==c, 1],
                            c=[colors(c)], marker='o', alpha=0.6, s=25, edgecolors='none',
                            label=FAULT_LABELS[c])
        axes3[i].set_title(f'{METHOD_TITLES[m]}', fontsize=14, fontweight='bold')
        axes3[i].set_xticks([])
        axes3[i].set_yticks([])
        for sp in axes3[i].spines.values():
            sp.set_linewidth(1.5)
    axes3[3].legend(fontsize=7, ncol=2, loc='best', framealpha=0.9, markerscale=1.2,
                    title='× Source  ○ Target', title_fontsize=8)
    plt.tight_layout(pad=1.5)
    plt.savefig(f'{out_prefix}_detail.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved {out_prefix}_detail.png')


if __name__ == '__main__':
    device = 'cuda:1' if torch.cuda.is_available() else 'cpu'
    feat_dir = 'bjtu_tsne_features'
    os.makedirs(feat_dir, exist_ok=True)

    print(f'\n{"="*60}')
    print(f'  BJTU t-SNE: task 3->2')
    print(f'{"="*60}')

    for mname, margs in CONFIGS.items():
        print(f'\n  Training {mname} ...')
        cmd = f"{BASE} --transfer_task \"[[3],[2]]\" {margs}"
        run_cmd(cmd)

        ckpts = glob.glob('./checkpoint/*/s_3_t_2/*/*.pth')
        if not ckpts:
            print(f'    No checkpoint for {mname}')
            continue
        ckpt = max(ckpts, key=os.path.getmtime)
        print(f'    Checkpoint: {ckpt}')

        sf, sl, tf, tl = extract_features(ckpt, device)
        np.savez(f'{feat_dir}/{mname}.npz',
                 src_features=sf, src_labels=sl, tgt_features=tf, tgt_labels=tl)
        print(f'    Features saved ({len(sf)}+{len(tf)} samples)')

    print(f'\n  Plotting t-SNE ...')
    plot_all(feat_dir, 'bjtu_tsne')

    print('\nAll BJTU t-SNE plots generated!')
