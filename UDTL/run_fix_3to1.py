import subprocess, re, csv, time
import numpy as np
from datetime import datetime

COMMON = ("--data_name multi_CWRU --data_dir ./CWRU --batch_size 32 "
          "--max_epoch 200 --source_sample_ratio 0.2 --print_step 999")
BASE = f"python train_advanced.py {COMMON} "
TASK = '"[[3],[1]]"'

def run_n(cmd, n=5):
    accs = []
    for _ in range(n):
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.communicate()[0]
        found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
        accs.append(round(max(float(a) for a in found) * 100, 2) if found else 0)
    return accs, round(np.mean(accs), 2), round(np.std(accs), 2)

csv_file = f"Fix3to1_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Config", "Runs", "Mean", "Std"])

# 1. 先跑5次当前配置确认是否是随机波动
print("=== 当前IEFG-CDAN配置 (5次) ===", flush=True)
cmd = (f"{BASE} --transfer_task {TASK} "
       "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
       "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.0 "
       "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0")
accs, mean, std = run_n(cmd, 5)
print(f"  Current: {mean} ± {std}  {accs}")
with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Current_T1.0_w10_r20_th0.8", str(accs), mean, std])

# 2. 调参尝试
configs = {
    "T0.5_w10": "--entropy_temperature 0.5 --warmup_epoch 10 --ramp_epoch 20 --tau_high 0.8 --tau_low 0.5",
    "T1.0_w20": "--entropy_temperature 1.0 --warmup_epoch 20 --ramp_epoch 20 --tau_high 0.8 --tau_low 0.5",
    "T1.0_w5":  "--entropy_temperature 1.0 --warmup_epoch 5 --ramp_epoch 20 --tau_high 0.8 --tau_low 0.5",
    "T1.0_w10_th0.7": "--entropy_temperature 1.0 --warmup_epoch 10 --ramp_epoch 20 --tau_high 0.7 --tau_low 0.5",
    "T1.0_w10_th0.9": "--entropy_temperature 1.0 --warmup_epoch 10 --ramp_epoch 20 --tau_high 0.9 --tau_low 0.5",
    "T1.0_w10_r30": "--entropy_temperature 1.0 --warmup_epoch 10 --ramp_epoch 30 --tau_high 0.8 --tau_low 0.5",
}

print("\n=== 调参搜索 (各3次) ===", flush=True)
for cname, cargs in configs.items():
    cmd = (f"{BASE} --transfer_task {TASK} "
           f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
           f"--lam_entropy 0.0 --tau_low 0.5 {cargs}")
    accs, mean, std = run_n(cmd, 3)
    print(f"  {cname}: {mean} ± {std}  {accs}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow([cname, str(accs), mean, std])

# 3. 也跑下DANN和CDANN-FG做对比
print("\n=== Baselines (各3次) ===", flush=True)
for mname, margs in [
    ("DANN", "--method DA --domain_adversarial True --adversarial_loss DA"),
    ("CDANN_FG", "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
     "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 --tau_high 1.1 --tau_low -0.1 --entropy_temperature 100"),
]:
    cmd = f"{BASE} --transfer_task {TASK} {margs}"
    accs, mean, std = run_n(cmd, 3)
    print(f"  {mname}: {mean} ± {std}  {accs}")
    with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow([mname, str(accs), mean, std])

print(f"\nDone: {csv_file}")
