import subprocess, re, csv, time, sys, os
import numpy as np
from datetime import datetime

PYTHON = sys.executable
COMMON = ("--data_name multi_BJTU --data_dir ./BJTU --batch_size 64 "
          "--max_epoch 200 --print_step 999")
BASE = f"{PYTHON} train_advanced.py {COMMON} "

def run_1(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    return round(max(float(a) for a in found) * 100, 2) if found else 0

TASKS = [
    ('"[[3],[0]]"', "3->0"),
    ('"[[0],[2]]"', "0->2"),
    ('"[[2],[0]]"', "2->0"),
    ('"[[1],[2]]"', "1->2"),
    ('"[[2],[3]]"', "2->3"),
    ('"[[0],[1]]"', "0->1"),
]

configs = [
    {"name": "A_w50_t9",     "warmup": 50, "ramp": 40, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "B_w100_t9",    "warmup":100, "ramp": 40, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "C_w80_t9",     "warmup": 80, "ramp": 40, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "D_w30_T5_t9",  "warmup": 30, "ramp": 40, "T": 5.0, "tau_h": 0.9, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "E_w100_t8",    "warmup":100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
]

csv_file = f"BJTU_tuning2_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Config", "Task", "warmup", "ramp", "T", "tau_h", "tau_l", "lam_e", "Acc"])

for cfg in configs:
    for task_str, task_name in TASKS:
        cmd = (f"{BASE} --transfer_task {task_str} "
               f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
               f"--warmup_epoch {cfg['warmup']} --ramp_epoch {cfg['ramp']} "
               f"--entropy_temperature {cfg['T']} "
               f"--tau_high {cfg['tau_h']} --tau_low {cfg['tau_l']} "
               f"--lam_entropy {cfg['lam_e']}")
        print(f"  [{task_name}] {cfg['name']} ...", end=" ", flush=True)
        acc = run_1(cmd)
        print(f"{acc}%")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow([cfg['name'], task_name,
                                    cfg['warmup'], cfg['ramp'], cfg['T'],
                                    cfg['tau_h'], cfg['tau_l'], cfg['lam_e'], acc])

print(f"\nDone: {csv_file}")
