#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
在20%数据+200epoch下做小规模参数组合搜索，找到最优IEFG-CDAN配置
然后用最优配置重跑核心对比实验
"""
import os, sys, re, csv, time, subprocess
import numpy as np
from datetime import datetime

DATA_DIR = "./CWRU"
BASE = ("python train_advanced.py --data_name multi_CWRU --data_dir ./CWRU "
        "--batch_size 32 --max_epoch 200 --source_sample_ratio 0.2 --print_step 999 "
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG ")

TASK = '"[[3],[0]]"'  # 用这个任务调参
N_RUNS = 3

def run_and_extract(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    accs = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    return round(max(float(a) for a in accs) * 100, 2) if accs else 0

def run_n(cmd, n=3):
    accs = [run_and_extract(cmd) for _ in range(n)]
    return round(np.mean(accs), 2), round(np.std(accs), 2), accs

# ========== Phase 1: 参数组合搜索 ==========
print("="*60)
print("  Phase 1: 参数组合搜索 (3次均值)")
print("="*60)

combos = [
    {"T": 1.0, "warmup": 20, "ramp": 20, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"T": 1.0, "warmup": 20, "ramp": 20, "tau_h": 0.7, "tau_l": 0.5, "lam_e": 0.0},
    {"T": 1.0, "warmup": 10, "ramp": 20, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"T": 1.0, "warmup": 20, "ramp": 30, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"T": 0.5, "warmup": 20, "ramp": 20, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"T": 1.0, "warmup": 20, "ramp": 20, "tau_h": 0.8, "tau_l": 0.3, "lam_e": 0.0},
    {"T": 1.0, "warmup": 20, "ramp": 20, "tau_h": 0.6, "tau_l": 0.3, "lam_e": 0.0},
]

csv_file = f"ParamSearch_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["T", "warmup", "ramp", "tau_h", "tau_l", "lam_e", "Mean", "Std", "Runs"])

best_mean = 0
best_combo = None

for c in combos:
    cmd = (f"{BASE} --transfer_task {TASK} "
           f"--entropy_temperature {c['T']} --warmup_epoch {c['warmup']} --ramp_epoch {c['ramp']} "
           f"--tau_high {c['tau_h']} --tau_low {c['tau_l']} --lam_entropy {c['lam_e']}")
    label = f"T={c['T']},w={c['warmup']},r={c['ramp']},τh={c['tau_h']},τl={c['tau_l']}"
    print(f"\n  {label} ...", flush=True)
    mean, std, accs = run_n(cmd, N_RUNS)
    print(f"  => {mean} ± {std}  ({accs})")

    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow([c['T'], c['warmup'], c['ramp'], c['tau_h'], c['tau_l'], c['lam_e'],
                                mean, std, str(accs)])
    if mean > best_mean:
        best_mean = mean
        best_combo = c

print(f"\n  BEST: {best_combo} => {best_mean}%")

# ========== Phase 2: 用最优参数重跑核心对比 ==========
print("\n" + "="*60)
print(f"  Phase 2: 用最优参数重跑核心对比 (4任务×5方法×3次)")
print(f"  最优: T={best_combo['T']}, warmup={best_combo['warmup']}, "
      f"ramp={best_combo['ramp']}, τh={best_combo['tau_h']}, τl={best_combo['tau_l']}")
print("="*60)

TASKS = [
    ('"[[3],[0]]"', "3->0"),
    ('"[[3],[0,1,2]]"', "3->012"),
    ('"[[0],[1,2,3]]"', "0->123"),
    ('"[[2],[0,1,3]]"', "2->013"),
]

METHODS = {
    "Source_Only": "--method DG --max_epoch 200 --source_sample_ratio 0.2",
    "DAN": ("--method DA --distance_metric True --distance_loss MK-MMD "
            "--max_epoch 200 --source_sample_ratio 0.2"),
    "DANN": ("--method DA --domain_adversarial True --adversarial_loss DA "
             "--max_epoch 200 --source_sample_ratio 0.2"),
    "CDANN_FG": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
        "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100 "
        "--max_epoch 200 --source_sample_ratio 0.2"
    ),
    "IEFG_CDAN": (
        f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        f"--warmup_epoch {best_combo['warmup']} --ramp_epoch {best_combo['ramp']} "
        f"--lam_entropy {best_combo['lam_e']} "
        f"--tau_high {best_combo['tau_h']} --tau_low {best_combo['tau_l']} "
        f"--entropy_temperature {best_combo['T']} "
        f"--max_epoch 200 --source_sample_ratio 0.2"
    ),
}

BASE2 = "python train_advanced.py --data_name multi_CWRU --data_dir ./CWRU --batch_size 32 --print_step 999 "
csv_file2 = f"FinalComparison_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file2, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Task", "Method", "Run1", "Run2", "Run3", "Mean", "Std"])

for task_str, task_name in TASKS:
    for mname, margs in METHODS.items():
        cmd = f"{BASE2} --transfer_task {task_str} {margs}"
        print(f"\n  [{task_name}] {mname} ...", flush=True)
        mean, std, accs = run_n(cmd, N_RUNS)
        print(f"  => {mean} ± {std}")
        with open(csv_file2, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow([task_name, mname] + accs + [mean, std])

print(f"\nAll done! Results: {csv_file2}")
