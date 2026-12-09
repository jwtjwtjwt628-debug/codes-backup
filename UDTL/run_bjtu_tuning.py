import subprocess, re, csv, time
import numpy as np
from datetime import datetime

COMMON = ("--data_name multi_BJTU --data_dir ./BJTU --batch_size 64 "
          "--max_epoch 200 --print_step 999")
BASE = f"python train_advanced.py {COMMON} "

def run_1(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    return round(max(float(a) for a in found) * 100, 2) if found else 0

TASKS = [
    ('"[[3],[0]]"', "3->0"),
    ('"[[0],[2]]"', "0->2"),
]

configs = [
    {"name": "w30_r40_T2",   "warmup": 30, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "w50_r40_T2",   "warmup": 50, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "w80_r40_T2",   "warmup": 80, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "w50_r60_T2",   "warmup": 50, "ramp": 60, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "w30_r40_T5",   "warmup": 30, "ramp": 40, "T": 5.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "w50_r40_T5",   "warmup": 50, "ramp": 40, "T": 5.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "w80_r60_T5",   "warmup": 80, "ramp": 60, "T": 5.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "w50_r40_T2_t9","warmup": 50, "ramp": 40, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "w50_r40_T2_t7","warmup": 50, "ramp": 40, "T": 2.0, "tau_h": 0.7, "tau_l": 0.3, "lam_e": 0.0},
    {"name": "w50_r40_T2_ent","warmup":50, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.1},
    {"name": "w80_r40_T5_ent","warmup":80, "ramp": 40, "T": 5.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.1},
    {"name": "w100_r40_T2",  "warmup":100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
]

csv_file = f"BJTU_tuning_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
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
