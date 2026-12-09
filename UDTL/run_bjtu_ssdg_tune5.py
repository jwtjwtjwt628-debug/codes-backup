import subprocess, re, csv, sys, os
import numpy as np
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
print(f"Working directory: {os.getcwd()}")

PYTHON = sys.executable
BASE_COMMON = ("--data_name multi_BJTU --data_dir ./BJTU --batch_size 64 "
               "--print_step 999 --cuda_device 3")
N_RUNS = 5

def run_1(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    if not found:
        err_lines = [l for l in out.split('\n') if 'error' in l.lower() or 'Error' in l or 'Traceback' in l]
        if err_lines:
            print(f"\n  ERROR: {err_lines[-1][:200]}")
    return round(max(float(a) for a in found) * 100, 2) if found else 0

TASK_STR = '"[[2],[0,1,3]]"'
TASK_NAME = "[2]->[0,1,3]"

configs = [
    {"name": "S_ep250", "max_epoch": 250, "warmup": 180, "ramp": 80, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    {"name": "S_ep300", "max_epoch": 300, "warmup": 180, "ramp": 80, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    {"name": "M_ep300", "max_epoch": 300, "warmup": 180, "ramp": 80, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5},
    {"name": "S_ep300_r100", "max_epoch": 300, "warmup": 180, "ramp": 100, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
]

csv_file = f"BJTU_ssdg_tune5_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    cols = ["Task", "Config"] + [f"Run{i+1}" for i in range(N_RUNS)] + ["Mean", "Std"]
    csv.writer(f).writerow(cols)

total = len(configs) * N_RUNS
done = 0

for cfg in configs:
    accs = []
    for run in range(N_RUNS):
        done += 1
        cmd = (f"{PYTHON} train_advanced.py {BASE_COMMON} "
               f"--max_epoch {cfg['max_epoch']} "
               f"--transfer_task {TASK_STR} "
               f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
               f"--warmup_epoch {cfg['warmup']} --ramp_epoch {cfg['ramp']} "
               f"--entropy_temperature {cfg['T']} "
               f"--tau_high {cfg['tau_h']} --tau_low {cfg['tau_l']} "
               f"--lam_entropy 0.0")
        print(f"  [{done}/{total}] {cfg['name']} run{run+1} ...", end=" ", flush=True)
        acc = run_1(cmd)
        accs.append(acc)
        print(f"{acc}%")
    mean_acc = round(np.mean(accs), 2)
    std_acc = round(np.std(accs), 2)
    print(f"    => {cfg['name']}: {mean_acc}±{std_acc}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow([TASK_NAME, cfg['name']] + accs + [mean_acc, std_acc])

print(f"\nDone: {csv_file}")
