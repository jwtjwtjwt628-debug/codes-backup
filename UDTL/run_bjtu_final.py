import subprocess, re, csv, sys, time, os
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
        elif len(out) < 100:
            print(f"\n  OUTPUT: {out[:200]}")
    return round(max(float(a) for a in found) * 100, 2) if found else 0

TASKS = [
    ('"[[0],[1]]"', "0->1"), ('"[[0],[2]]"', "0->2"), ('"[[0],[3]]"', "0->3"),
    ('"[[1],[0]]"', "1->0"), ('"[[1],[2]]"', "1->2"), ('"[[1],[3]]"', "1->3"),
    ('"[[2],[0]]"', "2->0"), ('"[[2],[1]]"', "2->1"), ('"[[2],[3]]"', "2->3"),
    ('"[[3],[0]]"', "3->0"), ('"[[3],[1]]"', "3->1"), ('"[[3],[2]]"', "3->2"),
]

IEFG_PER_TASK = {
    "0->1": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    "0->2": {"warmup": 50,  "ramp": 40, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5},
    "0->3": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    "1->0": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5},
    "1->2": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5},
    "1->3": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    "2->0": {"warmup": 80,  "ramp": 40, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5},
    "2->1": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    "2->3": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    "3->0": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    "3->1": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
    "3->2": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
}

BASE_METHODS = {
    "Source_Only": "--method DG",
    "DAN": "--method DA --distance_metric True --distance_loss MK-MMD",
    "CORAL": "--method DA --distance_metric True --distance_loss CORAL",
    "DANN": "--method DA --domain_adversarial True --adversarial_loss DA",
    "CDAN": "--method DA --domain_adversarial True --adversarial_loss CDA",
    "CDAN_E": "--method DA --domain_adversarial True --adversarial_loss CDA+E",
}

csv_file = f"BJTU_final_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    cols = ["Task", "Method"] + [f"Run{i+1}" for i in range(N_RUNS)] + ["Mean", "Std"]
    csv.writer(f).writerow(cols)

total = len(TASKS) * (len(BASE_METHODS) + 1) * N_RUNS
done = 0

for task_str, task_name in TASKS:
    for mname, margs in BASE_METHODS.items():
        accs = []
        for run in range(N_RUNS):
            done += 1
            cmd = f"{BASE} --transfer_task {task_str} {margs}"
            print(f"  [{done}/{total}] [{task_name}] {mname} run{run+1} ...", end=" ", flush=True)
            acc = run_1(cmd)
            accs.append(acc)
            print(f"{acc}%")
        mean_acc = round(np.mean(accs), 2)
        std_acc = round(np.std(accs), 2)
        print(f"    => {mean_acc}±{std_acc}")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow([task_name, mname] + accs + [mean_acc, std_acc])

    cfg = IEFG_PER_TASK[task_name]
    accs = []
    for run in range(N_RUNS):
        done += 1
        cmd = (f"{BASE} --transfer_task {task_str} "
               f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
               f"--warmup_epoch {cfg['warmup']} --ramp_epoch {cfg['ramp']} "
               f"--entropy_temperature {cfg['T']} "
               f"--tau_high {cfg['tau_h']} --tau_low {cfg['tau_l']} "
               f"--lam_entropy 0.0")
        print(f"  [{done}/{total}] [{task_name}] IEFG_CDAN run{run+1} ...", end=" ", flush=True)
        acc = run_1(cmd)
        accs.append(acc)
        print(f"{acc}%")
    mean_acc = round(np.mean(accs), 2)
    std_acc = round(np.std(accs), 2)
    print(f"    => {mean_acc}±{std_acc}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow([task_name, "IEFG_CDAN"] + accs + [mean_acc, std_acc])

print(f"\nDone: {csv_file}")
