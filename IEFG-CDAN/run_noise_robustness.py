#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
噪声鲁棒性实验
================================================================================
在源域和目标域信号中添加不同强度的高斯噪声，评估各方法的抗噪性能。
模拟工业现场传感器噪声环境。

设置:
  - 数据集: CWRU, 任务 [3]→[0]
  - 方法: Source Only / DANN / CDAN / CDAN+E / IEFG-CDAN
  - 噪声强度 (sigma): 0 (clean) / 0.1 / 0.2 / 0.5 / 1.0 / 2.0
    (对 mean-std 归一化信号, 近似 SNR: ∞ / 20 / 14 / 6 / 0 / -6 dB)
  - noise_scope=all: 噪声同时作用于训练和测试数据
  - 源域 20% 样本, 每组 3 次独立运行

用法:
  python run_noise_robustness.py
  python run_noise_robustness.py --runs 5
  python run_noise_robustness.py --sigmas 0 0.1 0.5 1.0
  python run_noise_robustness.py --plot_only results/noise_robustness.csv
"""

import os, re, csv, time
import subprocess
import numpy as np
from datetime import datetime

DATA_DIR = "./CWRU"
BATCH_SIZE = 32
EPOCH = 200
RATIO = 0.2
TASK = '"[[3],[0]]"'
NUM_DISC = 10

PYTHON = "conda run -n iefg python"
COMMON = (f"--data_name multi_CWRU --data_dir {DATA_DIR} --batch_size {BATCH_SIZE} "
          f"--max_epoch {EPOCH} --source_sample_ratio {RATIO} "
          f"--num_discriminators {NUM_DISC} --print_step 999 --noise_scope all")

IEFG_ARGS = ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
             "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.1 "
             "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0")

METHODS = {
    "Source_Only": "--method DG",
    "DANN":        "--method DA --domain_adversarial True --adversarial_loss DA",
    "CDAN":        "--method DA --domain_adversarial True --adversarial_loss CDA",
    "CDAN+E":      "--method DA --domain_adversarial True --adversarial_loss CDA+E",
    "IEFG-CDAN":   IEFG_ARGS,
}

SIGMAS = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0]


def sigma_to_snr_db(sigma):
    if sigma <= 0:
        return float('inf')
    return round(-20 * np.log10(sigma), 1)


def run_and_extract(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    accs = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    return round(max(float(a) for a in accs) * 100, 2) if accs else None


def run_n_times(cmd, n=3):
    accs = []
    for i in range(n):
        acc = run_and_extract(cmd)
        accs.append(acc if acc else 0)
        print(f"    run{i+1}: {acc}%", flush=True)
        time.sleep(1)
    return accs, round(np.mean(accs), 2), round(np.std(accs), 2)


def plot_results(csv_file, out_png=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = {}
    with open(csv_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row['Method']
            sigma = float(row['Sigma'])
            mean = float(row['Mean'])
            std = float(row['Std'])
            if method not in data:
                data[method] = {'sigmas': [], 'means': [], 'stds': []}
            data[method]['sigmas'].append(sigma)
            data[method]['means'].append(mean)
            data[method]['stds'].append(std)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    markers = ['o', 'D', 'v', 'p', '*']
    colors = ['#888888', '#ff7f0e', '#9467bd', '#d62728', '#e41a1c']

    # 按 sigma 画
    ax = axes[0]
    for i, (method, d) in enumerate(data.items()):
        ax.errorbar(d['sigmas'], d['means'], yerr=d['stds'],
                    marker=markers[i % len(markers)], color=colors[i % len(colors)],
                    label=method, linewidth=1.5, markersize=6, capsize=3)
    ax.set_xlabel('Noise Sigma (σ)', fontsize=12)
    ax.set_ylabel('Target Domain Accuracy (%)', fontsize=12)
    ax.set_title('Noise Robustness (Task 3→0, CWRU)', fontsize=13)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.3)

    # 按近似 SNR 画
    ax = axes[1]
    for i, (method, d) in enumerate(data.items()):
        snrs = [sigma_to_snr_db(s) if s > 0 else 40 for s in d['sigmas']]
        ax.errorbar(snrs, d['means'], yerr=d['stds'],
                    marker=markers[i % len(markers)], color=colors[i % len(colors)],
                    label=method, linewidth=1.5, markersize=6, capsize=3)
    ax.set_xlabel('Approx. SNR (dB)', fontsize=12)
    ax.set_ylabel('Target Domain Accuracy (%)', fontsize=12)
    ax.set_title('Noise Robustness by SNR (Task 3→0, CWRU)', fontsize=13)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()

    if out_png is None:
        out_png = csv_file.replace('.csv', '.png')
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    print(f"图表已保存: {out_png}")
    plt.close(fig)


def main(sigmas=None, n_runs=3):
    if sigmas is None:
        sigmas = SIGMAS

    os.makedirs('results', exist_ok=True)
    csv_file = f"results/noise_robustness_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"

    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Sigma", "SNR_dB", "Method"] +
                               [f"Run{i+1}" for i in range(n_runs)] +
                               ["Mean", "Std"])

    for sigma in sigmas:
        snr = sigma_to_snr_db(sigma)
        snr_str = f"{snr:.0f}" if snr != float('inf') else "inf"
        print(f"\n{'='*60}")
        print(f"  噪声 sigma={sigma}, 近似 SNR≈{snr_str} dB")
        print(f"{'='*60}")

        for mname, margs in METHODS.items():
            print(f"\n  [σ={sigma}] {mname}:", flush=True)
            noise_arg = f"--noise_sigma {sigma}" if sigma > 0 else ""
            cmd = (f"{PYTHON} train_advanced.py {COMMON} "
                   f"--transfer_task {TASK} {noise_arg} {margs}")
            accs, mean, std = run_n_times(cmd, n_runs)
            print(f"    => {mean} ± {std}")
            with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow([sigma, snr_str, mname] + accs + [mean, std])

    print(f"\nCSV 已保存: {csv_file}")
    plot_results(csv_file)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--sigmas', type=float, nargs='+', default=None,
                    help='自定义噪声强度列表, 如 --sigmas 0 0.1 0.5 1.0')
    ap.add_argument('--plot_only', type=str, default=None,
                    help='仅从已有 CSV 画图, 不跑实验')
    a = ap.parse_args()

    if a.plot_only:
        plot_results(a.plot_only)
    else:
        main(sigmas=a.sigmas, n_runs=a.runs)
