import subprocess, re, csv
import numpy as np

COMMON = ("--data_name multi_CWRU --data_dir ./CWRU --batch_size 32 "
          "--max_epoch 200 --source_sample_ratio 0.2 --print_step 999")
BASE = f"python train_advanced.py {COMMON} "
TASK = '"[[0],[3]]"'

def run_n(cmd, n=5):
    accs = []
    for _ in range(n):
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.communicate()[0]
        found = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
        accs.append(round(max(float(a) for a in found) * 100, 2) if found else 0)
    return accs, round(np.mean(accs), 2), round(np.std(accs), 2)

print("=== 0->3 IEFG-CDAN 当前配置 (5次) ===", flush=True)
cmd = (f"{BASE} --transfer_task {TASK} "
       "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
       "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.0 "
       "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0")
accs, mean, std = run_n(cmd, 5)
print(f"  IEFG-CDAN: {mean} ± {std}  {accs}")

print("\n=== 0->3 CDAN (5次) ===", flush=True)
cmd2 = (f"{BASE} --transfer_task {TASK} "
        "--method DA --domain_adversarial True --adversarial_loss CDA")
accs2, mean2, std2 = run_n(cmd2, 5)
print(f"  CDAN: {mean2} ± {std2}  {accs2}")

print("\nDone")
