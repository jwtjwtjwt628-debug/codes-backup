import os, sys, re, csv, time, subprocess
import numpy as np
from datetime import datetime

COMMON = ("--data_name multi_CWRU --data_dir ./CWRU --batch_size 32 "
          "--max_epoch 200 --source_sample_ratio 0.2 --print_step 999")
BASE = f"python train_advanced.py {COMMON} "
N_RUNS = 3

def run_n(cmd, n=3):
    accs = []
    for _ in range(n):
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.communicate()[0]
        found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
        accs.append(round(max(float(a) for a in found) * 100, 2) if found else 0)
    return accs, round(np.mean(accs), 2), round(np.std(accs), 2)

domains = [0, 1, 2, 3]
tasks = [(s, t) for s in domains for t in domains if s != t]

methods = {
    "Source_Only": "--method DG",
    "DAN": "--method DA --distance_metric True --distance_loss MK-MMD",
    "DANN": "--method DA --domain_adversarial True --adversarial_loss DA",
    "CDANN_FG": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
        "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100"
    ),
    "IEFG_CDAN": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.0 "
        "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0"
    ),
}

csv_file = f"FullMatrix_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Source", "Target", "Gap", "Method", "Run1", "Run2", "Run3", "Mean", "Std"])

for s, t in tasks:
    gap = abs(s - t)
    task_str = f'"[[{s}],[{t}]]"'
    for mname, margs in methods.items():
        cmd = f"{BASE} --transfer_task {task_str} {margs}"
        print(f"  [{s}->{t}] (gap={gap}) {mname} ...", end=" ", flush=True)
        accs, mean, std = run_n(cmd, N_RUNS)
        print(f"{mean} ± {std}")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow([s, t, gap, mname] + accs + [mean, std])

print(f"\nDone: {csv_file}")
