import subprocess, re, csv, time
import numpy as np
from datetime import datetime

COMMON = ("--data_name multi_CWRU --data_dir ./CWRU --batch_size 32 "
          "--max_epoch 200 --source_sample_ratio 0.2 --print_step 999")
BASE = f"python train_advanced.py {COMMON} "
N_RUNS = 3
TASK = '"[[1],[0,2,3]]"'
TASK_NAME = "[1]->[0,2,3]"

def run_n(cmd, n=3):
    accs = []
    for _ in range(n):
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.communicate()[0]
        found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
        accs.append(round(max(float(a) for a in found) * 100, 2) if found else 0)
    return accs, round(np.mean(accs), 2), round(np.std(accs), 2)

methods = {
    "Source_Only": "--method DG",
    "DAN": "--method DA --distance_metric True --distance_loss MK-MMD",
    "DANN": "--method DA --domain_adversarial True --adversarial_loss DA",
    "IEFG_CDAN": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.0 "
        "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0"
    ),
}

csv_file = f"SSDG_missing_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Task", "Method", "Run1", "Run2", "Run3", "Mean", "Std"])

print(f"=== 补跑 {TASK_NAME} ===", flush=True)
for mname, margs in methods.items():
    cmd = f"{BASE} --transfer_task {TASK} {margs}"
    print(f"  {mname} ...", end=" ", flush=True)
    accs, mean, std = run_n(cmd, N_RUNS)
    print(f"{mean} ± {std}  {accs}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow([TASK_NAME, mname] + accs + [mean, std])

print(f"\nDone: {csv_file}")
