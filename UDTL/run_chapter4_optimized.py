#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
第四章优化参数重复实验
- 场景1: 极限条件 (10%数据 + 噪声 + 100epoch), 用优化后的参数
- 场景2: 适中难度 (20%数据 + 200epoch, 无噪声), 更接近实际工业场景
"""

import os, sys, re, csv, time
import subprocess
import numpy as np
from datetime import datetime

DATA_DIR = "./CWRU"
BATCH_SIZE = 32
BASE = f"python train_advanced.py --data_name multi_CWRU --data_dir {DATA_DIR} --batch_size {BATCH_SIZE} "

TASKS = [
    ('"[[3],[0]]"', "3->0"),
    ('"[[3],[0,1,2]]"', "3->012"),
    ('"[[0],[1,2,3]]"', "0->123"),
    ('"[[2],[0,1,3]]"', "2->013"),
]

N_RUNS = 3


def make_methods(epoch):
    return {
        "Source_Only": f"--method DG --max_epoch {epoch}",
        "DAN": f"--method DA --distance_metric True --distance_loss MK-MMD --max_epoch {epoch}",
        "DANN": f"--method DA --domain_adversarial True --adversarial_loss DA --max_epoch {epoch}",
        "CDANN_FG": (
            f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            f"--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
            f"--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100 "
            f"--max_epoch {epoch}"
        ),
        "IEFG_CDAN": (
            f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
            f"--warmup_epoch 5 --ramp_epoch 20 --lam_entropy 0.0 "
            f"--tau_high 0.8 --tau_low 0.5 --entropy_temperature 0.5 "
            f"--max_epoch {epoch}"
        ),
    }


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


def run_scenario(scenario_name, sample_ratio, noise_sigma, epoch, csv_file):
    methods = make_methods(epoch)
    print(f"\n{'='*60}")
    print(f"  {scenario_name}: ratio={sample_ratio}, noise={noise_sigma}, epoch={epoch}")
    print(f"{'='*60}")

    for task_str, task_name in TASKS:
        for mname, margs in methods.items():
            accs = []
            for run in range(N_RUNS):
                cmd = (f"{BASE} --transfer_task {task_str} {margs} "
                       f"--source_sample_ratio {sample_ratio} --noise_sigma {noise_sigma} "
                       f"--print_step 999")
                print(f"  [{task_name}] {mname} run {run+1}/{N_RUNS} ...", end=" ", flush=True)
                acc = run_and_extract(cmd)
                accs.append(acc if acc else 0)
                print(f"{acc}%")
                time.sleep(1)

            mean_acc = round(np.mean(accs), 2)
            std_acc = round(np.std(accs), 2)
            print(f"  => {mname}: {mean_acc} +/- {std_acc}\n")

            with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow([scenario_name, task_name, mname] + accs + [mean_acc, std_acc])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=str, default='both', choices=['extreme', 'moderate', 'both'])
    args = parser.parse_args()

    csv_file = f"Chapter4_optimized_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["Scenario", "Task", "Method", "Run1", "Run2", "Run3", "Mean", "Std"])

    if args.scenario in ('extreme', 'both'):
        run_scenario("Extreme_optimized", 0.1, 0.05, 100, csv_file)

    if args.scenario in ('moderate', 'both'):
        run_scenario("Moderate", 0.2, 0.0, 200, csv_file)

    print(f"\nAll done! Results: {csv_file}")
