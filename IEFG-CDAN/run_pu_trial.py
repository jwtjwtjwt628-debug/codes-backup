#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
PU (Paderborn) 跨工况试用实验
================================================================================
目的: 在第二个数据集上验证 IEFG-CDAN 是否仍优于对比方法, 以及 PU 是否比 CWRU
      更难(基线不再饱和)——回答“效果是否符合预期”。

设置:
  - 数据集: PU, 4 工况域 × 6 类, signal_size=2048, 源域 20% 样本
  - 任务: 3→0 与 0→3 (转速 900↔1500rpm + 径向力变化, 域偏移最大, 最能体现差异)
  - 方法: Source Only / DANN / CDAN / CDAN+E / IEFG-CDAN
  - 每组 3 次独立运行, 报告均值±标准差

用法:
  python run_pu_trial.py
  python run_pu_trial.py --task 30      # 只跑 3->0
  python run_pu_trial.py --runs 5 --epoch 150
"""

import os, sys, re, csv, time
import subprocess
import numpy as np
from datetime import datetime

DATA_DIR = "./PU"
BATCH_SIZE = 32
EPOCH = 200
RATIO = 0.2
NUM_DISC = 6                       # PU 6 类 -> K=6 细粒度判别器
COMMON = (f"--data_name multi_PU --data_dir {DATA_DIR} --batch_size {BATCH_SIZE} "
          f"--max_epoch {EPOCH} --source_sample_ratio {RATIO} "
          f"--num_discriminators {NUM_DISC} --print_step 999")
BASE = f"python train_advanced.py {COMMON} "

# IEFG-CDAN 配置(与 CWRU 终稿一致: warmup=10, ramp=20, T=1.0, τ_high=0.8, λ_ent=0.1)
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

TASKS = {
    "30": '"[[3],[0]]"',     # 900rpm -> 1500rpm
    "03": '"[[0],[3]]"',     # 1500rpm -> 900rpm
}


def run_and_extract(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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


def main(task_filter=None, n_runs=3, epoch=None):
    global EPOCH
    if epoch:
        EPOCH = epoch
    csv_file = f"PU_trial_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Task", "Method", "Run1", "Run2", "Run3", "Mean", "Std"])

    results = {}  # task -> {method: (mean,std)}
    for tkey, tstr in TASKS.items():
        if task_filter and tkey != task_filter:
            continue
        results[tkey] = {}
        for mname, margs in METHODS.items():
            print(f"\n[{tkey}] {mname}:", flush=True)
            cmd = f"{BASE} --transfer_task {tstr} {margs}"
            accs, mean, std = run_n_times(cmd, n_runs)
            print(f"  => {mean} ± {std}")
            with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow([tkey, mname] + accs + [mean, std])
            results[tkey][mname] = (mean, std)

    # ----- 汇总表 -----
    print("\n" + "=" * 70)
    print("  PU 跨工况试用结果汇总 (源域 20% 样本, 200 epoch, 3 次均值±标准差)")
    print("=" * 70)
    methods = list(METHODS.keys())
    header = f"{'任务':<8}" + "".join(f"{m:<14}" for m in methods)
    print(header)
    print("-" * len(header))
    for tkey in results:
        row = f"{tkey:<8}"
        for m in methods:
            if m in results[tkey]:
                mean, std = results[tkey][m]
                row += f"{mean:>5.2f}±{std:<5.2f}  "
            else:
                row += f"{'--':<14}"
        print(row)
    print("-" * len(header))
    print(f"\nCSV 已保存: {csv_file}")
    print("预期判读: PU 上基线(Source Only/DANN)应明显低于 CWRU(不再 99%+ 饱和);")
    print("          IEFG-CDAN 应在大域偏移任务(3->0)上领先 CDAN/CDAN+E。")


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=str, default=None, choices=['30', '03'],
                    help='只跑指定任务, 默认两个都跑')
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--epoch', type=int, default=None)
    a = ap.parse_args()
    main(task_filter=a.task, n_runs=a.runs, epoch=a.epoch)
