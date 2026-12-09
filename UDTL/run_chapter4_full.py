#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
第四章完整实验运行脚本
Usage:
    python run_chapter4_full.py --exp main       # 实验1: 12组 [x]->[x]
    python run_chapter4_full.py --exp ssdg       # 实验2: 4组 [x]->[x,x,x]
    python run_chapter4_full.py --exp multi_da   # 实验3: 4组 [x,x,x]->[x]
    python run_chapter4_full.py --exp ablation   # 实验4: 消融实验
    python run_chapter4_full.py --exp sensitivity # 实验5: 参数敏感性
    python run_chapter4_full.py --exp all         # 全部实验
"""

import os
import sys
import re
import csv
import time
import subprocess
import argparse
from datetime import datetime

DATA_DIR = "./CWRU"
MAX_EPOCH = 300
BATCH_SIZE = 32

BASE_DA = (
    "python train_advanced.py "
    f"--data_name multi_CWRU --data_dir {DATA_DIR} "
    f"--max_epoch {MAX_EPOCH} --batch_size {BATCH_SIZE} "
)

BASE_DG = BASE_DA.replace("--max_epoch", "--method DG --max_epoch")


def run_and_extract(cmd, desc=""):
    print(f"\n{'='*70}")
    print(f"  {desc}")
    print(f"  CMD: {cmd}")
    print(f"{'='*70}")

    process = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    output = ""
    while True:
        char = process.stdout.read(1)
        if not char and process.poll() is not None:
            break
        sys.stdout.write(char)
        sys.stdout.flush()
        output += char

    accuracies = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', output)
    if accuracies:
        best = round(max(float(a) for a in accuracies) * 100, 2)
    else:
        best = "Error"

    print(f"\n  -> Best accuracy: {best}%")
    time.sleep(2)
    return best


def write_csv(csv_file, rows):
    with open(csv_file, mode='a', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        for row in rows:
            writer.writerow(row)


# ======================================================================
# 实验1: 单源→单目标 [x]->[x] 12组任务
# ======================================================================
def run_main(csv_file):
    domains = [0, 1, 2, 3]
    methods = {
        "Source_Only": "--method DG",
        "DAN_MMD": "--method DA --distance_metric True --distance_loss MK-MMD",
        "DANN_Global": "--method DA --domain_adversarial True --adversarial_loss DA",
        "CDANN": "--method DA --domain_adversarial True --adversarial_loss CDA",
        "CDANN_FG": "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                    "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 --tau_high 1.1 --tau_low -0.1 "
                    "--entropy_temperature 100",
        "IEFG_CDAN": "--method DA --domain_adversarial True --adversarial_loss CDANN-FG",
    }

    for s in domains:
        for t in domains:
            if s == t:
                continue
            task = f'"[[{s}],[{t}]]"'
            for mname, margs in methods.items():
                cmd = f"{BASE_DA} --transfer_task {task} {margs}"
                acc = run_and_extract(cmd, f"[Main] {s}->{t} | {mname}")
                write_csv(csv_file, [["Main", f"{s}->{t}", mname, acc]])


# ======================================================================
# 实验2: 单源域泛化 [x]->[x,x,x]
# ======================================================================
def run_ssdg(csv_file):
    domains = [0, 1, 2, 3]
    methods = {
        "Source_Only": "--method DG",
        "DANN_Global": "--method DA --domain_adversarial True --adversarial_loss DA",
        "CDANN_FG": "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                    "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 --tau_high 1.1 --tau_low -0.1 "
                    "--entropy_temperature 100",
        "IEFG_CDAN": "--method DA --domain_adversarial True --adversarial_loss CDANN-FG",
    }

    for src in domains:
        tgts = [d for d in domains if d != src]
        tgt_str = ','.join(map(str, tgts))
        task = f'"[[{src}],[{tgt_str}]]"'
        for mname, margs in methods.items():
            cmd = f"{BASE_DA} --transfer_task {task} {margs}"
            acc = run_and_extract(cmd, f"[SSDG] [{src}]->[{tgt_str}] | {mname}")
            write_csv(csv_file, [["SSDG", f"[{src}]->[{tgt_str}]", mname, acc]])


# ======================================================================
# 实验3: 多源→单目标 [x,x,x]->[x]
# ======================================================================
def run_multi_da(csv_file):
    domains = [0, 1, 2, 3]
    methods = {
        "DANN_Global": "--method DA --domain_adversarial True --adversarial_loss DA",
        "IEFG_CDAN": "--method DA --domain_adversarial True --adversarial_loss CDANN-FG",
    }

    for tgt in domains:
        srcs = [d for d in domains if d != tgt]
        src_str = ','.join(map(str, srcs))
        task = f'"[[{src_str}],[{tgt}]]"'
        for mname, margs in methods.items():
            cmd = f"{BASE_DA} --transfer_task {task} {margs}"
            acc = run_and_extract(cmd, f"[MultiDA] [{src_str}]->[{tgt}] | {mname}")
            write_csv(csv_file, [["MultiDA", f"[{src_str}]->[{tgt}]", mname, acc]])


# ======================================================================
# 实验4: 消融实验
# ======================================================================
def run_ablation(csv_file):
    tasks = [
        ('"[[3],[0]]"', "3->0"),
        ('"[[3],[0,1,2]]"', "3->012"),
    ]

    configs = {
        "A1_DANN": "--method DA --domain_adversarial True --adversarial_loss DA",
        "A2_CDANN_FG_original": (
            "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
            "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100"
        ),
        "A3_plus_boltzmann_entropy": (
            "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
            "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 1.0"
        ),
        "A4_plus_curriculum": (
            "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            "--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0 "
            "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 1.0"
        ),
        "A5_plus_dual_threshold": (
            "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            "--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0 "
            "--tau_high 0.9 --tau_low 0.5 --entropy_temperature 1.0"
        ),
        "A6_full_IEFG_CDAN": (
            "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            "--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0.1 "
            "--tau_high 0.9 --tau_low 0.5 --entropy_temperature 1.0"
        ),
    }

    for task_str, task_name in tasks:
        for cname, cargs in configs.items():
            cmd = f"{BASE_DA} --transfer_task {task_str} {cargs}"
            acc = run_and_extract(cmd, f"[Ablation] {task_name} | {cname}")
            write_csv(csv_file, [["Ablation", task_name, cname, acc]])


# ======================================================================
# 实验5: 参数敏感性
# ======================================================================
def run_sensitivity(csv_file):
    task = '"[[3],[0]]"'
    base_iefg = ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                 "--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0.1 "
                 "--tau_high 0.9 --tau_low 0.5 --entropy_temperature 1.0")

    # (a) Entropy temperature
    for T in [0.1, 0.5, 1.0, 2.0, 5.0]:
        args = base_iefg.replace("--entropy_temperature 1.0", f"--entropy_temperature {T}")
        cmd = f"{BASE_DA} --transfer_task {task} {args}"
        acc = run_and_extract(cmd, f"[Sensitivity] Temperature T={T}")
        write_csv(csv_file, [["Sensitivity_T", f"T={T}", "IEFG_CDAN", acc]])

    # (b) Warmup epoch
    for w in [5, 10, 20, 30, 50]:
        args = base_iefg.replace("--warmup_epoch 10", f"--warmup_epoch {w}")
        cmd = f"{BASE_DA} --transfer_task {task} {args}"
        acc = run_and_extract(cmd, f"[Sensitivity] Warmup={w}")
        write_csv(csv_file, [["Sensitivity_Warmup", f"W={w}", "IEFG_CDAN", acc]])

    # (c) Dual threshold
    for th in [0.7, 0.8, 0.9, 0.95]:
        for tl in [0.3, 0.4, 0.5, 0.6]:
            if tl >= th:
                continue
            args = base_iefg.replace("--tau_high 0.9", f"--tau_high {th}").replace("--tau_low 0.5", f"--tau_low {tl}")
            cmd = f"{BASE_DA} --transfer_task {task} {args}"
            acc = run_and_extract(cmd, f"[Sensitivity] tau_h={th}, tau_l={tl}")
            write_csv(csv_file, [["Sensitivity_Threshold", f"H={th}_L={tl}", "IEFG_CDAN", acc]])


# ======================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, required=True,
                        choices=['main', 'ssdg', 'multi_da', 'ablation', 'sensitivity', 'all'])
    args = parser.parse_args()

    csv_file = f"Chapter4_{args.exp}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Experiment", "Task", "Method", "Best Acc (%)"])

    print(f"\nResults -> {csv_file}\n")

    if args.exp in ('main', 'all'):
        run_main(csv_file)
    if args.exp in ('ssdg', 'all'):
        run_ssdg(csv_file)
    if args.exp in ('multi_da', 'all'):
        run_multi_da(csv_file)
    if args.exp in ('ablation', 'all'):
        run_ablation(csv_file)
    if args.exp in ('sensitivity', 'all'):
        run_sensitivity(csv_file)

    print(f"\nAll experiments done! Results: {csv_file}")
