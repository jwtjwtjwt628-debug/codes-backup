import subprocess, re, csv, sys, os
import numpy as np
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
print(f"Working directory: {os.getcwd()}")

PYTHON = sys.executable
COMMON = ("--data_name multi_BJTU --data_dir ./BJTU --batch_size 64 "
          "--max_epoch 200 --print_step 999 --cuda_device 3")
BASE = f"{PYTHON} train_advanced.py {COMMON} "

def run_1(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    if not found:
        err_lines = [l for l in out.split('\n') if 'error' in l.lower() or 'Error' in l or 'Traceback' in l]
        if err_lines:
            print(f"\n  ERROR: {err_lines[-1][:200]}")
    return round(max(float(a) for a in found) * 100, 2) if found else 0

TASKS = [
    ('"[[2],[0]]"', "2->0"),
    ('"[[3],[0]]"', "3->0"),
    ('"[[1],[2]]"', "1->2"),
    ('"[[3],[2]]"', "3->2"),
]

configs = [
    {"name": "F_w150_t8",    "warmup":150, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "G_w100_r60_t8","warmup":100, "ramp": 60, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "H_w100_T1_t8", "warmup":100, "ramp": 40, "T": 1.0, "tau_h": 0.8, "tau_l": 0.5, "lam_e": 0.0},
    {"name": "I_w100_t7",    "warmup":100, "ramp": 40, "T": 2.0, "tau_h": 0.7, "tau_l": 0.4, "lam_e": 0.0},
    {"name": "J_w150_r60_t9","warmup":150, "ramp": 60, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5, "lam_e": 0.0},
]

csv_file = f"BJTU_tuning4_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Config", "Task", "warmup", "ramp", "T", "tau_h", "tau_l", "lam_e", "Acc"])

total = len(configs) * len(TASKS)
done = 0

for cfg in configs:
    for task_str, task_name in TASKS:
        done += 1
        cmd = (f"{BASE} --transfer_task {task_str} "
               f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
               f"--warmup_epoch {cfg['warmup']} --ramp_epoch {cfg['ramp']} "
               f"--entropy_temperature {cfg['T']} "
               f"--tau_high {cfg['tau_h']} --tau_low {cfg['tau_l']} "
               f"--lam_entropy {cfg['lam_e']}")
        print(f"  [{done}/{total}] [{task_name}] {cfg['name']} ...", end=" ", flush=True)
        acc = run_1(cmd)
        print(f"{acc}%")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow([cfg['name'], task_name,
                                    cfg['warmup'], cfg['ramp'], cfg['T'],
                                    cfg['tau_h'], cfg['tau_l'], cfg['lam_e'], acc])

print(f"\nDone: {csv_file}")
