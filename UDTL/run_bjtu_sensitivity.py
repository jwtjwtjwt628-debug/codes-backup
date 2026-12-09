import subprocess, re, csv, sys, os
import numpy as np
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
print(f"Working directory: {os.getcwd()}")

PYTHON = sys.executable
COMMON = ("--data_name multi_BJTU --data_dir ./BJTU --batch_size 64 "
          "--max_epoch 200 --print_step 999 --cuda_device 0")
BASE = f"{PYTHON} train_advanced.py {COMMON} "
N_RUNS = 3

TASK_STR = '"[[3],[2]]"'
TASK_NAME = "3->2"

# Base config for 3->2 (from ablation A4): warmup=150, ramp=60, T=2.0, tau_h=0.9, tau_l=0.5
BASE_CFG = {"warmup": 150, "ramp": 60, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5}

def run_1(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    if not found:
        err_lines = [l for l in out.split('\n') if 'error' in l.lower() or 'Error' in l or 'Traceback' in l]
        if err_lines:
            print(f"\n  ERROR: {err_lines[-1][:200]}")
    return round(max(float(a) for a in found) * 100, 2) if found else 0

def run_config(cfg, label):
    accs = []
    for run in range(N_RUNS):
        cmd = (f"{BASE} --transfer_task {TASK_STR} "
               f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
               f"--warmup_epoch {cfg['warmup']} --ramp_epoch {cfg['ramp']} "
               f"--entropy_temperature {cfg['T']} "
               f"--tau_high {cfg['tau_h']} --tau_low {cfg['tau_l']} "
               f"--lam_entropy 0.0")
        print(f"    {label} run{run+1} ...", end=" ", flush=True)
        acc = run_1(cmd)
        accs.append(acc)
        print(f"{acc}%")
    mean_acc = round(np.mean(accs), 2)
    std_acc = round(np.std(accs), 2)
    print(f"      => {label}: {mean_acc}±{std_acc}")
    return mean_acc, std_acc, accs

csv_file = f"BJTU_sensitivity_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    cols = ["Parameter", "Value"] + [f"Run{i+1}" for i in range(N_RUNS)] + ["Mean", "Std"]
    csv.writer(f).writerow(cols)

# (a) Temperature T
print("\n" + "="*60)
print("  (a) Temperature T sensitivity")
print("="*60)
T_values = [0.5, 1.0, 1.5, 2.0, 3.0]
for T in T_values:
    cfg = {**BASE_CFG, "T": T}
    mean, std, accs = run_config(cfg, f"T={T}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["T", T] + accs + [mean, std])

# (b) Warmup epoch
print("\n" + "="*60)
print("  (b) Warmup sensitivity")
print("="*60)
warmup_values = [0, 50, 100, 150, 200]
for w in warmup_values:
    cfg = {**BASE_CFG, "warmup": w}
    mean, std, accs = run_config(cfg, f"warmup={w}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["warmup", w] + accs + [mean, std])

# (c) tau_high (tau_low=0.5)
print("\n" + "="*60)
print("  (c) tau_high sensitivity")
print("="*60)
tau_values = [0.6, 0.7, 0.8, 0.9, 0.95]
for tau in tau_values:
    cfg = {**BASE_CFG, "tau_h": tau}
    mean, std, accs = run_config(cfg, f"tau_h={tau}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(["tau_high", tau] + accs + [mean, std])

print(f"\nDone: {csv_file}")
