#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
源域标注比例敏感性实验
================================================================================
验证不同源域标注比例下各方法的性能变化，支撑"数据稀缺"叙事。

设置:
  - 数据集: CWRU, 任务 [3]→[0] (域偏移最大)
  - 方法: Source Only / DAN / CORAL / DANN / CDAN / CDAN+E / IEFG-CDAN
  - 源域标注比例: 5% / 10% / 20% / 50% / 100%
  - 每组 3 次独立运行

用法:
  python run_ratio_sensitivity.py
  python run_ratio_sensitivity.py --runs 5
  python run_ratio_sensitivity.py --ratios 0.1 0.2 0.5
  python run_ratio_sensitivity.py --plot_only results/ratio_sensitivity.csv
"""

import os, re, csv, time
import subprocess
import numpy as np
from datetime import datetime

DATA_DIR = "./CWRU"
BATCH_SIZE = 32
EPOCH = 200
TASK = '"[[3],[0]]"'
NUM_DISC = 10

PYTHON = "conda run -n iefg python"
COMMON = (f"--data_name multi_CWRU --data_dir {DATA_DIR} --batch_size {BATCH_SIZE} "
          f"--max_epoch {EPOCH} --num_discriminators {NUM_DISC} --print_step 999")

IEFG_ARGS = ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
             "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.1 "
             "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0")

METHODS = {
    "Source_Only": "--method DG",
    "DAN":         "--method DA --distance_metric True --distance_loss MK-MMD",
    "CORAL":       "--method DA --distance_metric True --distance_loss CORAL",
    "DANN":        "--method DA --domain_adversarial True --adversarial_loss DA",
    "CDAN":        "--method DA --domain_adversarial True --adversarial_loss CDA",
    "CDAN+E":      "--method DA --domain_adversarial True --adversarial_loss CDA+E",
    "IEFG-CDAN":   IEFG_ARGS,
}

RATIOS = [0.05, 0.1, 0.2, 0.5, 1.0]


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
            ratio = float(row['Ratio'])
            mean = float(row['Mean'])
            std = float(row['Std'])
            if method not in data:
                data[method] = {'ratios': [], 'means': [], 'stds': []}
            data[method]['ratios'].append(ratio)
            data[method]['means'].append(mean)
            data[method]['stds'].append(std)

    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ['o', 's', '^', 'D', 'v', 'p', '*']
    colors = ['#888888', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#d62728', '#e41a1c']

    for i, (method, d) in enumerate(data.items()):
        ratios_pct = [r * 100 for r in d['ratios']]
        ax.errorbar(ratios_pct, d['means'], yerr=d['stds'],
                    marker=markers[i % len(markers)], color=colors[i % len(colors)],
                    label=method, linewidth=1.5, markersize=6, capsize=3)

    ax.set_xlabel('Source Domain Label Ratio (%)', fontsize=12)
    ax.set_ylabel('Target Domain Accuracy (%)', fontsize=12)
    ax.set_title('Label Ratio Sensitivity (Task 3→0, CWRU)', fontsize=13)
    ax.set_xticks([5, 10, 20, 50, 100])
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=max(0, ax.get_ylim()[0] - 2))

    if out_png is None:
        out_png = csv_file.replace('.csv', '.png')
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    print(f"图表已保存: {out_png}")
    plt.close(fig)


def main(ratios=None, n_runs=3):
    if ratios is None:
        ratios = RATIOS

    os.makedirs('results', exist_ok=True)
    csv_file = f"results/ratio_sensitivity_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"

    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Ratio", "Method"] +
                               [f"Run{i+1}" for i in range(n_runs)] +
                               ["Mean", "Std"])

    for ratio in ratios:
        print(f"\n{'='*60}")
        print(f"  源域标注比例: {ratio*100:.0f}%")
        print(f"{'='*60}")
        for mname, margs in METHODS.items():
            print(f"\n  [{ratio*100:.0f}%] {mname}:", flush=True)
            cmd = (f"{PYTHON} train_advanced.py {COMMON} "
                   f"--transfer_task {TASK} --source_sample_ratio {ratio} {margs}")
            accs, mean, std = run_n_times(cmd, n_runs)
            print(f"    => {mean} ± {std}")
            with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow([ratio, mname] + accs + [mean, std])

    print(f"\nCSV 已保存: {csv_file}")
    plot_results(csv_file)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--ratios', type=float, nargs='+', default=None,
                    help='自定义比例列表, 如 --ratios 0.1 0.2 0.5')
    ap.add_argument('--plot_only', type=str, default=None,
                    help='仅从已有 CSV 画图, 不跑实验')
    a = ap.parse_args()

    if a.plot_only:
        plot_results(a.plot_only)
    else:
        main(ratios=a.ratios, n_runs=a.runs)
