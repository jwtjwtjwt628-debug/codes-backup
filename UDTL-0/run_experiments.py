#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
Batch experiment runner for Chapter 4.
Usage:
    python run_experiments.py --experiment main        # 12 [x]->[x] tasks
    python run_experiments.py --experiment ssdg        # 4 [x]->[x,x,x] tasks
    python run_experiments.py --experiment multi_da    # 4 [x,x,x]->[x] DA tasks
    python run_experiments.py --experiment ablation    # ablation on [[3],[0]] and [[3],[0,1,2]]
    python run_experiments.py --experiment sensitivity # parameter sensitivity
    python run_experiments.py --experiment all         # run everything
"""

import os
import sys
import argparse
import subprocess
import json
from itertools import product

DATA_DIR = os.environ.get('CWRU_DATA_DIR', './data/CWRU')
CUDA_DEVICE = os.environ.get('CUDA_DEVICE', '0')
BASE_CMD = 'python train_iefg.py'
BASELINE_CMD = 'python train_advanced.py'

RESULTS_DIR = './results'


def run_cmd(cmd, desc=""):
    print(f"\n{'='*80}")
    print(f"Running: {desc}")
    print(f"CMD: {cmd}")
    print(f"{'='*80}")
    ret = subprocess.run(cmd, shell=True, capture_output=False)
    return ret.returncode


# ======================================================================
# Experiment 1: 12 single-source to single-target [x]->[x] tasks
# ======================================================================
def run_main_experiment():
    """12 tasks with 6 methods: Source Only, DAN, CORAL, DANN, CDANN, IEFG-CDAN"""
    domains = [0, 1, 2, 3]
    tasks = [(s, t) for s in domains for t in domains if s != t]

    for src, tgt in tasks:
        task_name = f"T_{src}_to_{tgt}"

        # 1. Source Only (ERM)
        cmd = (f'{BASELINE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
               f'--transfer_task "[[{src}],[{tgt}]]" --model_name cnn_features_1d '
               f'--domain_adversarial False --distance_metric False '
               f'--checkpoint_dir {RESULTS_DIR}/main/source_only '
               f'--cuda_device {CUDA_DEVICE} --max_epoch 200 --middle_epoch 200')
        run_cmd(cmd, f"Source Only: {src}->{tgt}")

        # 2. DAN (MMD)
        cmd = (f'{BASELINE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
               f'--transfer_task "[[{src}],[{tgt}]]" --model_name cnn_features_1d '
               f'--domain_adversarial False --distance_metric True --distance_loss MK-MMD '
               f'--checkpoint_dir {RESULTS_DIR}/main/dan '
               f'--cuda_device {CUDA_DEVICE}')
        run_cmd(cmd, f"DAN: {src}->{tgt}")

        # 3. CORAL
        cmd = (f'{BASELINE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
               f'--transfer_task "[[{src}],[{tgt}]]" --model_name cnn_features_1d '
               f'--domain_adversarial False --distance_metric True --distance_loss CORAL '
               f'--checkpoint_dir {RESULTS_DIR}/main/coral '
               f'--cuda_device {CUDA_DEVICE}')
        run_cmd(cmd, f"CORAL: {src}->{tgt}")

        # 4. DANN (global adversarial)
        cmd = (f'{BASELINE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
               f'--transfer_task "[[{src}],[{tgt}]]" --model_name cnn_features_1d '
               f'--domain_adversarial True --adversarial_loss DA '
               f'--checkpoint_dir {RESULTS_DIR}/main/dann '
               f'--cuda_device {CUDA_DEVICE}')
        run_cmd(cmd, f"DANN: {src}->{tgt}")

        # 5. CDANN (CDA+E from UDTL)
        cmd = (f'{BASELINE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
               f'--transfer_task "[[{src}],[{tgt}]]" --model_name cnn_features_1d '
               f'--domain_adversarial True --adversarial_loss CDA+E '
               f'--checkpoint_dir {RESULTS_DIR}/main/cdann '
               f'--cuda_device {CUDA_DEVICE}')
        run_cmd(cmd, f"CDANN: {src}->{tgt}")

        # 6. IEFG-CDAN (Ours)
        cmd = (f'{BASE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
               f'--transfer_task "[[{src}],[{tgt}]]" --model_name cnn_features_1d '
               f'--checkpoint_dir {RESULTS_DIR}/main/iefg_cdan '
               f'--cuda_device {CUDA_DEVICE}')
        run_cmd(cmd, f"IEFG-CDAN: {src}->{tgt}")


# ======================================================================
# Experiment 2: Single-Source Domain Generalization [x]->[x,x,x]
# ======================================================================
def run_ssdg_experiment():
    """4 SSDG tasks - the key experiment for demonstrating method value"""
    domains = [0, 1, 2, 3]

    for src in domains:
        targets = [d for d in domains if d != src]
        tgt_str = ','.join(map(str, targets))
        task_name = f"SSDG_{src}_to_{''.join(map(str, targets))}"

        methods = {
            'source_only': (f'{BASELINE_CMD} --domain_adversarial False --distance_metric False '
                           f'--max_epoch 200 --middle_epoch 200'),
            'dan': f'{BASELINE_CMD} --domain_adversarial False --distance_metric True --distance_loss MK-MMD',
            'coral': f'{BASELINE_CMD} --domain_adversarial False --distance_metric True --distance_loss CORAL',
            'dann': f'{BASELINE_CMD} --domain_adversarial True --adversarial_loss DA',
            'cdann': f'{BASELINE_CMD} --domain_adversarial True --adversarial_loss CDA+E',
            'iefg_cdan': BASE_CMD,
        }

        for method_name, method_cmd in methods.items():
            cmd = (f'{method_cmd} --data_name CWRU --data_dir {DATA_DIR} '
                   f'--transfer_task "[[{src}],[{tgt_str}]]" --model_name cnn_features_1d '
                   f'--checkpoint_dir {RESULTS_DIR}/ssdg/{method_name} '
                   f'--cuda_device {CUDA_DEVICE}')
            run_cmd(cmd, f"{method_name}: [{src}] -> [{tgt_str}]")


# ======================================================================
# Experiment 3: Multi-source to single-target [x,x,x]->[x]
# ======================================================================
def run_multi_da_experiment():
    """4 DA tasks + 4 DG tasks"""
    domains = [0, 1, 2, 3]

    for tgt in domains:
        sources = [d for d in domains if d != tgt]
        src_str = ','.join(map(str, sources))

        methods = {
            'source_only': (f'{BASELINE_CMD} --domain_adversarial False --distance_metric False '
                           f'--max_epoch 200 --middle_epoch 200'),
            'dann': f'{BASELINE_CMD} --domain_adversarial True --adversarial_loss DA',
            'cdann': f'{BASELINE_CMD} --domain_adversarial True --adversarial_loss CDA+E',
            'iefg_cdan': BASE_CMD,
        }

        for method_name, method_cmd in methods.items():
            cmd = (f'{method_cmd} --data_name CWRU --data_dir {DATA_DIR} '
                   f'--transfer_task "[[{src_str}],[{tgt}]]" --model_name cnn_features_1d '
                   f'--checkpoint_dir {RESULTS_DIR}/multi_da/{method_name} '
                   f'--cuda_device {CUDA_DEVICE}')
            run_cmd(cmd, f"{method_name}: [{src_str}] -> [{tgt}]")


# ======================================================================
# Experiment 4: Ablation study
# ======================================================================
def run_ablation_experiment():
    """
    Ablation on [[3],[0]] and [[3],[0,1,2]]
    A1: DANN baseline (global only)
    A2: CDANN (fine-grained only, no entropy weight)
    A3: CDANN + entropy weight (no curriculum, no dual-threshold)
    A4: Global + fine-grained + curriculum (no entropy weight)
    A5: Full method without dual-threshold
    A6: Full IEFG-CDAN
    """
    tasks = [
        ("[[3],[0]]", "3_to_0"),
        ("[[3],[0,1,2]]", "3_to_012"),
    ]

    ablation_configs = {
        'A1_DANN': (f'{BASELINE_CMD} --domain_adversarial True --adversarial_loss DA'),
        'A2_CDANN': (f'{BASELINE_CMD} --domain_adversarial True --adversarial_loss CDA+E'),
        'A3_CDANN_entropy': (f'{BASE_CMD} --warmup_epoch 0 --ramp_epoch 0 '
                              f'--tau_high 1.1 --tau_low -0.1 --lam_entropy 0.0'),
        'A4_curriculum_no_entropy': (f'{BASE_CMD} --entropy_temperature 100.0 '
                                      f'--tau_high 1.1 --tau_low -0.1'),
        'A5_no_dual_threshold': (f'{BASE_CMD} --tau_high 1.1 --tau_low -0.1'),
        'A6_full_IEFG': BASE_CMD,
    }

    for task_str, task_name in tasks:
        for config_name, config_cmd in ablation_configs.items():
            cmd = (f'{config_cmd} --data_name CWRU --data_dir {DATA_DIR} '
                   f'--transfer_task "{task_str}" --model_name cnn_features_1d '
                   f'--checkpoint_dir {RESULTS_DIR}/ablation/{config_name}/{task_name} '
                   f'--cuda_device {CUDA_DEVICE}')
            run_cmd(cmd, f"Ablation {config_name}: {task_str}")


# ======================================================================
# Experiment 5: Parameter sensitivity
# ======================================================================
def run_sensitivity_experiment():
    task_str = "[[3],[0]]"

    # (a) Entropy temperature
    for T in [0.1, 0.5, 1.0, 2.0, 5.0]:
        cmd = (f'{BASE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
               f'--transfer_task "{task_str}" --model_name cnn_features_1d '
               f'--entropy_temperature {T} '
               f'--checkpoint_dir {RESULTS_DIR}/sensitivity/temperature/T_{T} '
               f'--cuda_device {CUDA_DEVICE}')
        run_cmd(cmd, f"Temperature T={T}")

    # (b) Warmup epoch
    for warmup in [5, 10, 20, 30, 50]:
        cmd = (f'{BASE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
               f'--transfer_task "{task_str}" --model_name cnn_features_1d '
               f'--warmup_epoch {warmup} '
               f'--checkpoint_dir {RESULTS_DIR}/sensitivity/warmup/W_{warmup} '
               f'--cuda_device {CUDA_DEVICE}')
        run_cmd(cmd, f"Warmup={warmup}")

    # (c) Dual threshold
    for tau_h in [0.7, 0.8, 0.9, 0.95]:
        for tau_l in [0.3, 0.4, 0.5, 0.6]:
            if tau_l >= tau_h:
                continue
            cmd = (f'{BASE_CMD} --data_name CWRU --data_dir {DATA_DIR} '
                   f'--transfer_task "{task_str}" --model_name cnn_features_1d '
                   f'--tau_high {tau_h} --tau_low {tau_l} '
                   f'--checkpoint_dir {RESULTS_DIR}/sensitivity/threshold/H{tau_h}_L{tau_l} '
                   f'--cuda_device {CUDA_DEVICE}')
            run_cmd(cmd, f"tau_high={tau_h}, tau_low={tau_l}")


# ======================================================================
# Main
# ======================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, required=True,
                        choices=['main', 'ssdg', 'multi_da', 'ablation', 'sensitivity', 'all'])
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.experiment == 'main' or args.experiment == 'all':
        run_main_experiment()
    if args.experiment == 'ssdg' or args.experiment == 'all':
        run_ssdg_experiment()
    if args.experiment == 'multi_da' or args.experiment == 'all':
        run_multi_da_experiment()
    if args.experiment == 'ablation' or args.experiment == 'all':
        run_ablation_experiment()
    if args.experiment == 'sensitivity' or args.experiment == 'all':
        run_sensitivity_experiment()

    print("\nAll experiments completed!")
