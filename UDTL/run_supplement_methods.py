import subprocess, re, csv, time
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

NEW_METHODS = {
    "CORAL": "--method DA --distance_metric True --distance_loss CORAL",
    "CDAN": "--method DA --domain_adversarial True --adversarial_loss CDA",
    "CDAN_E": "--method DA --domain_adversarial True --adversarial_loss CDA+E",
}

# === 12组 [x]->[x] 全矩阵 ===
csv1 = f"Supplement_matrix_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv1, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Source", "Target", "Gap", "Method", "Run1", "Run2", "Run3", "Mean", "Std"])

print("=== 12组 [x]->[x] 全矩阵 ===", flush=True)
for s in range(4):
    for t in range(4):
        if s == t: continue
        gap = abs(s - t)
        task = f'"[[{s}],[{t}]]"'
        for mname, margs in NEW_METHODS.items():
            cmd = f"{BASE} --transfer_task {task} {margs}"
            print(f"  [{s}->{t}] {mname} ...", end=" ", flush=True)
            accs, mean, std = run_n(cmd, N_RUNS)
            print(f"{mean} ± {std}")
            with open(csv1, 'a', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow([s, t, gap, mname] + accs + [mean, std])

# === 4组 [x]->[x,x,x] SSDG ===
csv2 = f"Supplement_ssdg_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv2, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Task", "Method", "Run1", "Run2", "Run3", "Mean", "Std"])

print("\n=== 4组 [x]->[x,x,x] SSDG ===", flush=True)
for src in range(4):
    tgts = [d for d in range(4) if d != src]
    tgt_str = ','.join(map(str, tgts))
    task = f'"[[{src}],[{tgt_str}]]"'
    task_name = f"[{src}]->[{tgt_str}]"
    for mname, margs in NEW_METHODS.items():
        cmd = f"{BASE} --transfer_task {task} {margs}"
        print(f"  {task_name} {mname} ...", end=" ", flush=True)
        accs, mean, std = run_n(cmd, N_RUNS)
        print(f"{mean} ± {std}")
        with open(csv2, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow([task_name, mname] + accs + [mean, std])

print(f"\nDone! Files: {csv1}, {csv2}")
