#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
第四章补充实验:
  1. 3次重复实验取均值±标准差 (场景D极限条件)
  2. 参数敏感性分析
  3. t-SNE特征提取与可视化

Usage:
  python run_chapter4_supplement.py --exp repeat
  python run_chapter4_supplement.py --exp sensitivity
  python run_chapter4_supplement.py --exp tsne
  python run_chapter4_supplement.py --exp all
"""

import os, sys, re, csv, time, json, subprocess, argparse
import numpy as np
from datetime import datetime

DATA_DIR = "./CWRU"
BATCH_SIZE = 32
BASE = f"python train_advanced.py --data_name multi_CWRU --data_dir {DATA_DIR} --batch_size {BATCH_SIZE} "


def run_and_extract(cmd):
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    output = ""
    while True:
        char = process.stdout.read(1)
        if not char and process.poll() is not None:
            break
        output += char
    accuracies = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', output)
    if accuracies:
        return round(max(float(a) for a in accuracies) * 100, 2)
    return None


# ======================================================================
# 1. 3次重复实验 (场景D: 10%数据 + 噪声 + 100epoch)
# ======================================================================
def run_repeat():
    TASKS = [
        ('"[[3],[0]]"', "3->0"),
        ('"[[3],[0,1,2]]"', "3->012"),
        ('"[[0],[1,2,3]]"', "0->123"),
        ('"[[2],[0,1,3]]"', "2->013"),
    ]
    METHODS = {
        "Source_Only": "--method DG --max_epoch 100",
        "DAN": "--method DA --distance_metric True --distance_loss MK-MMD --max_epoch 100",
        "DANN": "--method DA --domain_adversarial True --adversarial_loss DA --max_epoch 100",
        "CDANN_FG": (
            "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
            "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100 --max_epoch 100"
        ),
        "IEFG_CDAN": (
            "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            "--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0.1 "
            "--tau_high 0.9 --tau_low 0.5 --entropy_temperature 1.0 --max_epoch 100"
        ),
    }
    N_RUNS = 3

    csv_file = f"Chapter4_repeat_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Task", "Method", "Run1", "Run2", "Run3", "Mean", "Std"])

    all_results = {}
    for task_str, task_name in TASKS:
        for mname, margs in METHODS.items():
            accs = []
            for run in range(N_RUNS):
                cmd = (f"{BASE} --transfer_task {task_str} {margs} "
                       f"--source_sample_ratio 0.1 --noise_sigma 0.05 --print_step 999")
                print(f"  [{task_name}] {mname} run {run+1}/{N_RUNS} ...", end=" ", flush=True)
                acc = run_and_extract(cmd)
                accs.append(acc if acc else 0)
                print(f"{acc}%")
                time.sleep(1)

            mean_acc = round(np.mean(accs), 2)
            std_acc = round(np.std(accs), 2)
            print(f"  => {mname}: {mean_acc} +/- {std_acc}\n")

            with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow([task_name, mname] + accs + [mean_acc, std_acc])

    print(f"\nRepeat results saved to: {csv_file}")


# ======================================================================
# 2. 参数敏感性 (在场景D的 [3]->[0] 任务上)
# ======================================================================
def run_sensitivity():
    task = '"[[3],[0]]"'
    common = ("--source_sample_ratio 0.1 --noise_sigma 0.05 --print_step 999 "
              "--method DA --domain_adversarial True --adversarial_loss CDANN-FG")

    csv_file = f"Chapter4_sensitivity_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Param", "Value", "Acc(%)"])

    # (a) Entropy temperature T
    print("\n=== Sensitivity: Entropy Temperature T ===")
    for T in [0.1, 0.5, 1.0, 2.0, 5.0]:
        cmd = (f"{BASE} --transfer_task {task} {common} --max_epoch 100 "
               f"--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0.1 "
               f"--tau_high 0.9 --tau_low 0.5 --entropy_temperature {T}")
        print(f"  T={T} ...", end=" ", flush=True)
        acc = run_and_extract(cmd)
        print(f"{acc}%")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow(["Temperature", T, acc])

    # (b) Warmup epoch
    print("\n=== Sensitivity: Warmup Epoch ===")
    for w in [0, 5, 10, 20, 30]:
        cmd = (f"{BASE} --transfer_task {task} {common} --max_epoch 100 "
               f"--warmup_epoch {w} --ramp_epoch 30 --lam_entropy 0.1 "
               f"--tau_high 0.9 --tau_low 0.5 --entropy_temperature 1.0")
        print(f"  warmup={w} ...", end=" ", flush=True)
        acc = run_and_extract(cmd)
        print(f"{acc}%")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow(["Warmup", w, acc])

    # (c) Dual threshold tau_high
    print("\n=== Sensitivity: tau_high (tau_low fixed=0.5) ===")
    for th in [0.6, 0.7, 0.8, 0.9, 0.95]:
        cmd = (f"{BASE} --transfer_task {task} {common} --max_epoch 100 "
               f"--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0.1 "
               f"--tau_high {th} --tau_low 0.5 --entropy_temperature 1.0")
        print(f"  tau_high={th} ...", end=" ", flush=True)
        acc = run_and_extract(cmd)
        print(f"{acc}%")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow(["tau_high", th, acc])

    # (d) Entropy minimization weight
    print("\n=== Sensitivity: lam_entropy ===")
    for le in [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]:
        cmd = (f"{BASE} --transfer_task {task} {common} --max_epoch 100 "
               f"--warmup_epoch 10 --ramp_epoch 30 --lam_entropy {le} "
               f"--tau_high 0.9 --tau_low 0.5 --entropy_temperature 1.0")
        print(f"  lam_entropy={le} ...", end=" ", flush=True)
        acc = run_and_extract(cmd)
        print(f"{acc}%")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow(["lam_entropy", le, acc])

    print(f"\nSensitivity results saved to: {csv_file}")


# ======================================================================
# 3. t-SNE特征提取与可视化
# ======================================================================
def run_tsne():
    import torch
    from torch import nn
    sys.path.insert(0, '.')
    import models, datasets

    task_str = [[3], [0]]
    methods_config = {
        "Source_Only": {"args": "--method DG --max_epoch 100", "use_da": False},
        "DANN": {
            "args": "--method DA --domain_adversarial True --adversarial_loss DA --max_epoch 100",
            "use_da": True
        },
        "CDANN_FG": {
            "args": ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                     "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
                     "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100 --max_epoch 100"),
            "use_da": True
        },
        "IEFG_CDAN": {
            "args": ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                     "--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0.1 "
                     "--tau_high 0.9 --tau_low 0.5 --entropy_temperature 1.0 --max_epoch 100"),
            "use_da": True
        },
    }

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs('tsne_features', exist_ok=True)

    for mname, mconf in methods_config.items():
        print(f"\n=== Training {mname} for t-SNE ===")
        cmd = (f"{BASE} --transfer_task \"[[3],[0]]\" {mconf['args']} "
               f"--source_sample_ratio 0.1 --noise_sigma 0.05 --print_step 999")
        run_and_extract(cmd)

        # Find latest checkpoint
        import glob
        ckpt_pattern = './checkpoint/DA/s_3_t_0/*/best_model.pth' if mconf['use_da'] \
            else './checkpoint/DG/s_3_t_0/*/best_model.pth'
        ckpts = glob.glob(ckpt_pattern) + glob.glob('./checkpoint/*/s_3_t_0/*/*.pth')
        if not ckpts:
            print(f"  No checkpoint found for {mname}, skipping")
            continue
        ckpt = max(ckpts, key=os.path.getmtime)
        print(f"  Using checkpoint: {ckpt}")

        # Load model and extract features
        model = models.cnn_features_1d(False)
        bottleneck = nn.Sequential(nn.Linear(model.output_num(), 256), nn.ReLU(inplace=True), nn.Dropout())
        classifier = nn.Linear(256, 10)
        model_all = nn.Sequential(model, bottleneck, classifier)
        model_all.load_state_dict(torch.load(ckpt, map_location=device))
        model_all.to(device)
        model_all.eval()

        Dataset = datasets.multi_CWRU
        ds = Dataset(DATA_DIR, task_str, 'mean-std')
        _, src_val, _, tgt_val = ds.data_split(transfer_learning=True)

        def extract(dataset):
            loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)
            feats, labels_all = [], []
            with torch.no_grad():
                for x, lab in loader:
                    x = x.to(device)
                    f = bottleneck(model(x))
                    feats.append(f.cpu().numpy())
                    labels_all.append(lab.numpy())
            return np.concatenate(feats), np.concatenate(labels_all)

        src_f, src_l = extract(src_val)
        tgt_f, tgt_l = extract(tgt_val)

        np.savez(f'tsne_features/{mname}.npz',
                 src_features=src_f, src_labels=src_l % 100,
                 tgt_features=tgt_f, tgt_labels=tgt_l % 100)
        print(f"  Features saved: tsne_features/{mname}.npz")

    # Plot t-SNE
    print("\n=== Generating t-SNE plots ===")
    try:
        from sklearn.manifold import TSNE
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        FAULT_LABELS = ['N', 'IR7', 'IR14', 'IR21', 'B7', 'B14', 'B21', 'OR7', 'OR14', 'OR21']
        methods_order = ['Source_Only', 'DANN', 'CDANN_FG', 'IEFG_CDAN']
        titles = ['Source Only', 'DANN', 'CDANN-FG', 'IEFG-CDAN (Ours)']

        fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
        cmap = plt.cm.get_cmap('tab10', 10)

        for i, (mname, title) in enumerate(zip(methods_order, titles)):
            fpath = f'tsne_features/{mname}.npz'
            if not os.path.exists(fpath):
                axes[i].set_title(f'{title}\n(no data)')
                continue
            data = np.load(fpath)
            sf, sl, tf, tl = data['src_features'], data['src_labels'], data['tgt_features'], data['tgt_labels']

            all_f = np.concatenate([sf, tf])
            tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
            emb = tsne.fit_transform(all_f)
            ns = len(sf)

            for c in range(10):
                ms = sl == c
                mt = tl == c
                axes[i].scatter(emb[:ns][ms, 0], emb[:ns][ms, 1], c=[cmap(c)], marker='x', alpha=0.5, s=12)
                axes[i].scatter(emb[ns:][mt, 0], emb[ns:][mt, 1], c=[cmap(c)], marker='o', alpha=0.5, s=12,
                                label=FAULT_LABELS[c] if i == 3 else None)
            axes[i].set_title(title, fontsize=14, fontweight='bold')
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        axes[3].legend(fontsize=7, ncol=2, loc='upper right', framealpha=0.8)
        plt.tight_layout()
        plt.savefig('tsne_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("t-SNE plot saved: tsne_comparison.png")

        # Domain view (source vs target)
        fig2, axes2 = plt.subplots(1, 4, figsize=(24, 5.5))
        for i, (mname, title) in enumerate(zip(methods_order, titles)):
            fpath = f'tsne_features/{mname}.npz'
            if not os.path.exists(fpath):
                continue
            data = np.load(fpath)
            sf, tf = data['src_features'], data['tgt_features']
            all_f = np.concatenate([sf, tf])
            tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
            emb = tsne.fit_transform(all_f)
            ns = len(sf)
            axes2[i].scatter(emb[:ns, 0], emb[:ns, 1], c='red', marker='x', alpha=0.4, s=12, label='Source (3HP)')
            axes2[i].scatter(emb[ns:, 0], emb[ns:, 1], c='blue', marker='o', alpha=0.4, s=12, label='Target (0HP)')
            axes2[i].set_title(title, fontsize=14, fontweight='bold')
            axes2[i].set_xticks([])
            axes2[i].set_yticks([])
            if i == 0:
                axes2[i].legend(fontsize=10)
        plt.tight_layout()
        plt.savefig('tsne_domain_view.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("t-SNE domain view saved: tsne_domain_view.png")

    except Exception as e:
        print(f"t-SNE plotting failed: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, required=True, choices=['repeat', 'sensitivity', 'tsne', 'all'])
    args = parser.parse_args()

    if args.exp in ('repeat', 'all'):
        print("\n" + "="*60 + "\n  3次重复实验\n" + "="*60)
        run_repeat()
    if args.exp in ('sensitivity', 'all'):
        print("\n" + "="*60 + "\n  参数敏感性分析\n" + "="*60)
        run_sensitivity()
    if args.exp in ('tsne', 'all'):
        print("\n" + "="*60 + "\n  t-SNE可视化\n" + "="*60)
        run_tsne()

    print("\nAll supplementary experiments done!")
