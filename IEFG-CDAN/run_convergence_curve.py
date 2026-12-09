#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
训练收敛曲线实验
================================================================================
记录各方法每 epoch 的 target_val 准确率，绘制收敛曲线。
展示课程式训练（epoch 50 域适应启动、epoch 60/70 渐进门控）的设计效果。

设置:
  - 数据集: CWRU, 任务 [3]→[0]
  - 方法: Source Only / DANN / CDAN / CDAN+E / IEFG-CDAN
  - 源域 20% 样本, 200 epoch, 1 次运行

用法:
  python run_convergence_curve.py
  python run_convergence_curve.py --runs 3
  python run_convergence_curve.py --plot_only results/convergence_curves.csv
"""

import os, re, csv, time, glob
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
          f"--num_discriminators {NUM_DISC} --print_step 999")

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


def parse_log_for_curves(log_text):
    """从训练输出中提取每 epoch 的 target_val 准确率和 source_train loss。"""
    epochs = {}

    for line in log_text.split('\n'):
        m_tv = re.search(r'Epoch:\s*(\d+)\s+target_val-Loss:\s*([\d.]+)\s+target_val-Acc:\s*([\d.]+)', line)
        if m_tv:
            ep = int(m_tv.group(1))
            if ep not in epochs:
                epochs[ep] = {}
            epochs[ep]['target_val_loss'] = float(m_tv.group(2))
            epochs[ep]['target_val_acc'] = float(m_tv.group(3))

        m_st = re.search(r'Epoch:\s*(\d+)\s+source_train-Loss:\s*([\d.]+)\s+source_train-Acc:\s*([\d.]+)', line)
        if m_st:
            ep = int(m_st.group(1))
            if ep not in epochs:
                epochs[ep] = {}
            epochs[ep]['source_train_loss'] = float(m_st.group(2))
            epochs[ep]['source_train_acc'] = float(m_st.group(3))

    return epochs


def run_and_parse(cmd):
    """运行训练命令，返回完整输出和逐 epoch 解析结果。"""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    curves = parse_log_for_curves(out)
    return out, curves


def plot_results(csv_file, out_png=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = {}
    with open(csv_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row['Method']
            if method not in data:
                data[method] = {'epochs': [], 'target_acc': [], 'source_loss': []}
            data[method]['epochs'].append(int(row['Epoch']))
            data[method]['target_acc'].append(float(row['TargetValAcc']) * 100)
            sl = row.get('SourceTrainLoss', '')
            data[method]['source_loss'].append(float(sl) if sl else np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {'Source_Only': '#888888', 'DANN': '#ff7f0e', 'CDAN': '#9467bd',
              'CDAN+E': '#d62728', 'IEFG-CDAN': '#e41a1c'}
    linestyles = {'Source_Only': '--', 'DANN': '-.', 'CDAN': ':', 'CDAN+E': '-.',
                  'IEFG-CDAN': '-'}

    # 目标域准确率曲线
    ax = axes[0]
    for method, d in data.items():
        ax.plot(d['epochs'], d['target_acc'],
                label=method, color=colors.get(method, 'gray'),
                linestyle=linestyles.get(method, '-'),
                linewidth=2 if method == 'IEFG-CDAN' else 1.2, alpha=0.9)
    ax.axvline(x=50, color='gray', linestyle='--', alpha=0.5, label='DA starts (epoch 50)')
    ax.axvline(x=60, color='green', linestyle=':', alpha=0.4, label='FG gating starts (epoch 60)')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Target Domain Accuracy (%)', fontsize=12)
    ax.set_title('Convergence: Target Accuracy (Task 3→0)', fontsize=13)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3)

    # 源域训练损失曲线
    ax = axes[1]
    for method, d in data.items():
        valid = [(e, l) for e, l in zip(d['epochs'], d['source_loss']) if not np.isnan(l)]
        if valid:
            eps, losses = zip(*valid)
            ax.plot(eps, losses, label=method, color=colors.get(method, 'gray'),
                    linestyle=linestyles.get(method, '-'),
                    linewidth=2 if method == 'IEFG-CDAN' else 1.2, alpha=0.9)
    ax.axvline(x=50, color='gray', linestyle='--', alpha=0.5, label='DA starts')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Source Train Loss', fontsize=12)
    ax.set_title('Convergence: Source Loss (Task 3→0)', fontsize=13)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

    if out_png is None:
        out_png = csv_file.replace('.csv', '.png')
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    print(f"图表已保存: {out_png}")
    plt.close(fig)


def main(n_runs=1):
    os.makedirs('results', exist_ok=True)
    csv_file = f"results/convergence_curves_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"

    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Method", "Run", "Epoch", "TargetValAcc",
                                 "TargetValLoss", "SourceTrainLoss", "SourceTrainAcc"])

    for mname, margs in METHODS.items():
        for run in range(n_runs):
            print(f"\n{'='*50}")
            print(f"  {mname} (run {run+1}/{n_runs})")
            print(f"{'='*50}", flush=True)
            cmd = f"{PYTHON} train_advanced.py {COMMON} --transfer_task {TASK} {margs}"
            out, curves = run_and_parse(cmd)

            if not curves:
                print(f"  警告: 未能从输出中解析到 epoch 数据!")
                continue

            final_ep = max(curves.keys())
            final_acc = curves[final_ep].get('target_val_acc', 0)
            print(f"  最终 target_val_acc: {final_acc*100:.2f}% (epoch {final_ep})")

            with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                for ep in sorted(curves.keys()):
                    c = curves[ep]
                    writer.writerow([
                        mname, run + 1, ep,
                        c.get('target_val_acc', ''),
                        c.get('target_val_loss', ''),
                        c.get('source_train_loss', ''),
                        c.get('source_train_acc', ''),
                    ])
            time.sleep(1)

    print(f"\nCSV 已保存: {csv_file}")
    plot_results(csv_file)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=1,
                    help='每个方法运行次数 (默认 1 次, 收敛曲线通常只需 1 次)')
    ap.add_argument('--plot_only', type=str, default=None,
                    help='仅从已有 CSV 画图, 不跑实验')
    a = ap.parse_args()

    if a.plot_only:
        plot_results(a.plot_only)
    else:
        main(n_runs=a.runs)
