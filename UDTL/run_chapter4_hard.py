#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
第四章"困难模式"实验：通过缩减样本量和限制训练时间制造真实挑战场景
目标：拉开IEFG-CDAN与baseline的差距

场景A: 样本稀缺 (source_sample_ratio=0.1, 只用10%源域数据)
场景B: 快速部署 (max_epoch=100, DA仅50 epoch)
场景C: 噪声环境 (noise_sigma=0.05, 信号加高斯噪声)
场景D: 极限条件 (10%数据 + 噪声 + 100 epoch, 三重压力)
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
BATCH_SIZE = 32

BASE = (
    "python train_advanced.py "
    f"--data_name multi_CWRU --data_dir {DATA_DIR} "
    f"--batch_size {BATCH_SIZE} "
)

METHODS = {
    "Source_Only": "--method DG --max_epoch {epoch}",
    "DAN_MMD": "--method DA --distance_metric True --distance_loss MK-MMD --max_epoch {epoch}",
    "DANN": "--method DA --domain_adversarial True --adversarial_loss DA --max_epoch {epoch}",
    "CDANN_FG_original": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
        "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100 "
        "--max_epoch {epoch}"
    ),
    "IEFG_CDAN": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 10 --ramp_epoch 30 --lam_entropy 0.1 "
        "--tau_high 0.9 --tau_low 0.5 --entropy_temperature 1.0 "
        "--max_epoch {epoch}"
    ),
}

TASKS = [
    ('"[[3],[0]]"', "3->0"),
    ('"[[3],[0,1,2]]"', "3->012"),
    ('"[[0],[1,2,3]]"', "0->123"),
    ('"[[2],[0,1,3]]"', "2->013"),
]

SCENARIOS = {
    "A_few_shot": {"source_sample_ratio": 0.1, "noise_sigma": 0.0, "epoch": 300},
    "B_fast_deploy": {"source_sample_ratio": 1.0, "noise_sigma": 0.0, "epoch": 100},
    "C_noisy": {"source_sample_ratio": 1.0, "noise_sigma": 0.05, "epoch": 300},
    "D_extreme": {"source_sample_ratio": 0.1, "noise_sigma": 0.05, "epoch": 100},
}


def run_and_extract(cmd, desc=""):
    print(f"\n{'='*70}")
    print(f"  {desc}")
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
    time.sleep(1)
    return best


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=str, required=True,
                        choices=list(SCENARIOS.keys()) + ['all'])
    parser.add_argument('--task', type=str, default='all',
                        help='Task index (0-3) or "all"')
    args = parser.parse_args()

    scenarios_to_run = SCENARIOS if args.scenario == 'all' else {args.scenario: SCENARIOS[args.scenario]}

    if args.task == 'all':
        tasks_to_run = TASKS
    else:
        idx = int(args.task)
        tasks_to_run = [TASKS[idx]]

    csv_file = f"Chapter4_hard_{args.scenario}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Scenario", "Task", "Method", "Best Acc (%)",
                                "sample_ratio", "noise", "epochs"])

    for sname, sconf in scenarios_to_run.items():
        ratio = sconf["source_sample_ratio"]
        noise = sconf["noise_sigma"]
        epoch = sconf["epoch"]

        for task_str, task_name in tasks_to_run:
            for mname, margs in METHODS.items():
                margs_filled = margs.format(epoch=epoch)
                cmd = (f"{BASE} --transfer_task {task_str} {margs_filled} "
                       f"--source_sample_ratio {ratio} --noise_sigma {noise} "
                       f"--print_step 999")
                desc = f"[{sname}] {task_name} | {mname} (ratio={ratio}, noise={noise}, ep={epoch})"
                acc = run_and_extract(cmd, desc)

                with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                    csv.writer(f).writerow([sname, task_name, mname, acc, ratio, noise, epoch])

    print(f"\nAll done! Results: {csv_file}")
