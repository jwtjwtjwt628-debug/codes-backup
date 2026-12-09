import subprocess, re, csv, time
import numpy as np
from datetime import datetime

COMMON = ("--data_name multi_BJTU --data_dir ./BJTU --batch_size 64 "
          "--max_epoch 200 --print_step 999")
BASE = f"python train_advanced.py {COMMON} "
N_RUNS = 1  # 先跑1次看全貌

def run_1(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    return round(max(float(a) for a in found) * 100, 2) if found else 0

methods = {
    "Source_Only": "--method DG",
    "DAN": "--method DA --distance_metric True --distance_loss MK-MMD",
    "CORAL": "--method DA --distance_metric True --distance_loss CORAL",
    "DANN": "--method DA --domain_adversarial True --adversarial_loss DA",
    "CDAN": "--method DA --domain_adversarial True --adversarial_loss CDA",
    "CDAN_E": "--method DA --domain_adversarial True --adversarial_loss CDA+E",
    "IEFG_CDAN": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.0 "
        "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0"
    ),
}

domains = [0, 1, 2, 3]
csv_file = f"BJTU_matrix_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Source", "Target", "Method", "Acc"])

for s in domains:
    for t in domains:
        if s == t: continue
        task = f'"[[{s}],[{t}]]"'
        for mname, margs in methods.items():
            cmd = f"{BASE} --transfer_task {task} {margs}"
            print(f"  [{s}->{t}] {mname} ...", end=" ", flush=True)
            acc = run_1(cmd)
            print(f"{acc}%")
            with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow([s, t, mname, acc])

print(f"\nDone: {csv_file}")
