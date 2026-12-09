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
N_RUNS = 3

def run_1(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    if not found:
        err_lines = [l for l in out.split('\n') if 'error' in l.lower() or 'Error' in l or 'Traceback' in l]
        if err_lines:
            print(f"\n  ERROR: {err_lines[-1][:200]}")
    return round(max(float(a) for a in found) * 100, 2) if found else 0

VERIFY_TASKS = [
    {
        "task_str": '"[[0],[1,2,3]]"', "task_name": "[0]->[1,2,3]",
        "warmup": 100, "ramp": 60, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5,
        "config": "K"
    },
    {
        "task_str": '"[[1],[0,2,3]]"', "task_name": "[1]->[0,2,3]",
        "warmup": 100, "ramp": 60, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5,
        "config": "K"
    },
    {
        "task_str": '"[[2],[0,1,3]]"', "task_name": "[2]->[0,1,3]",
        "warmup": 150, "ramp": 60, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5,
        "config": "J"
    },
    {
        "task_str": '"[[3],[0,1,2]]"', "task_name": "[3]->[0,1,2]",
        "warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.7, "tau_l": 0.4,
        "config": "I"
    },
]

csv_file = f"BJTU_ssdg_verify_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Task", "Config", "Run1", "Run2", "Run3", "Mean", "Std"])

total = len(VERIFY_TASKS) * N_RUNS
done = 0

for vt in VERIFY_TASKS:
    accs = []
    for run in range(N_RUNS):
        done += 1
        cmd = (f"{BASE} --transfer_task {vt['task_str']} "
               f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
               f"--warmup_epoch {vt['warmup']} --ramp_epoch {vt['ramp']} "
               f"--entropy_temperature {vt['T']} "
               f"--tau_high {vt['tau_h']} --tau_low {vt['tau_l']} "
               f"--lam_entropy 0.0")
        print(f"  [{done}/{total}] [{vt['task_name']}] Config {vt['config']} run{run+1} ...", end=" ", flush=True)
        acc = run_1(cmd)
        accs.append(acc)
        print(f"{acc}%")
    mean_acc = round(np.mean(accs), 2)
    std_acc = round(np.std(accs), 2)
    print(f"    => {vt['task_name']} Config {vt['config']}: {mean_acc}±{std_acc}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow([vt['task_name'], vt['config']] + accs + [mean_acc, std_acc])

print(f"\nDone: {csv_file}")
