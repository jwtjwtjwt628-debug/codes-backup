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

def run_1(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    if not found:
        err_lines = [l for l in out.split('\n') if 'error' in l.lower() or 'Error' in l or 'Traceback' in l]
        if err_lines:
            print(f"\n  ERROR: {err_lines[-1][:200]}")
    return round(max(float(a) for a in found) * 100, 2) if found else 0

# Ablation tasks: 3->2 (single) and [3]->[0,1,2] (SSDG)
# Paralleling CWRU ablation which used [3]->[0] and [3]->[0,1,2]
TASKS = [
    ('"[[3],[2]]"', "3->2"),
    ('"[[3],[0,1,2]]"', "[3]->[0,1,2]"),
]

# A4 IEFG full config per task
A4_CFG = {
    "3->2":        {"warmup": 150, "ramp": 60, "T": 2.0, "tau_h": 0.9, "tau_l": 0.5},
    "[3]->[0,1,2]": {"warmup": 100, "ramp": 40, "T": 2.0, "tau_h": 0.8, "tau_l": 0.5},
}

# Ablation configs:
# A1 DANN: global adversarial baseline
# A2 +FG discriminator (no protection): fine-grained from epoch 0, no entropy filtering
# A3 +Progressive gating: with warmup/ramp, but no entropy filtering (tau_high=1.0, tau_low=0.0)
# A4 IEFG-CDAN: full method with entropy weighting + dual threshold

def get_ablation_configs(task_name):
    cfg = A4_CFG[task_name]
    return [
        {
            "name": "A1_DANN",
            "args": "--method DA --domain_adversarial True --adversarial_loss DA",
        },
        {
            "name": "A2_FG_noProt",
            "args": ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                     "--warmup_epoch 0 --ramp_epoch 0 "
                     f"--entropy_temperature {cfg['T']} "
                     "--tau_high 1.0 --tau_low 0.0 --lam_entropy 0.0"),
        },
        {
            "name": "A3_FG_gating",
            "args": ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                     f"--warmup_epoch {cfg['warmup']} --ramp_epoch {cfg['ramp']} "
                     f"--entropy_temperature {cfg['T']} "
                     "--tau_high 1.0 --tau_low 0.0 --lam_entropy 0.0"),
        },
        {
            "name": "A4_IEFG",
            "args": ("--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
                     f"--warmup_epoch {cfg['warmup']} --ramp_epoch {cfg['ramp']} "
                     f"--entropy_temperature {cfg['T']} "
                     f"--tau_high {cfg['tau_h']} --tau_low {cfg['tau_l']} --lam_entropy 0.0"),
        },
    ]

csv_file = f"BJTU_ablation_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    cols = ["Task", "Config"] + [f"Run{i+1}" for i in range(N_RUNS)] + ["Mean", "Std"]
    csv.writer(f).writerow(cols)

total = len(TASKS) * 4 * N_RUNS
done = 0

for task_str, task_name in TASKS:
    configs = get_ablation_configs(task_name)
    for cfg in configs:
        accs = []
        for run in range(N_RUNS):
            done += 1
            cmd = f"{BASE} --transfer_task {task_str} {cfg['args']}"
            print(f"  [{done}/{total}] [{task_name}] {cfg['name']} run{run+1} ...", end=" ", flush=True)
            acc = run_1(cmd)
            accs.append(acc)
            print(f"{acc}%")
        mean_acc = round(np.mean(accs), 2)
        std_acc = round(np.std(accs), 2)
        print(f"    => {task_name} {cfg['name']}: {mean_acc}±{std_acc}")
        with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow([task_name, cfg['name']] + accs + [mean_acc, std_acc])

print(f"\nDone: {csv_file}")
