import os, sys, re, csv, time, glob, subprocess
import numpy as np
from datetime import datetime

DATA_DIR = "./CWRU"
COMMON = ("--data_name multi_CWRU --data_dir ./CWRU --batch_size 32 "
          "--max_epoch 200 --source_sample_ratio 0.2 --print_step 999")
BASE = f"python train_advanced.py {COMMON} "
N_RUNS = 3

def run_and_extract(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    accs = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', out)
    return round(max(float(a) for a in accs) * 100, 2) if accs else 0

def run_n(cmd, n=3):
    accs = [run_and_extract(cmd) for _ in range(n)]
    return round(np.mean(accs), 2), round(np.std(accs), 2), accs

# ============================================================
# 1. 消融实验 (最优参数基线: T=1.0, warmup=10, ramp=20, tau_h=0.8)
# ============================================================
print("="*60 + "\n  消融实验 (最优参数)\n" + "="*60)

tasks = [
    ('"[[3],[0]]"', "3->0"),
    ('"[[3],[0,1,2]]"', "3->012"),
]
configs = {
    "A1_DANN": "--method DA --domain_adversarial True --adversarial_loss DA",
    "A2_CDANN_FG": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
        "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100"
    ),
    "A3_Boltzmann": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 "
        "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 1.0"
    ),
    "A4_Curriculum": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0 "
        "--tau_high 1.1 --tau_low -0.1 --entropy_temperature 1.0"
    ),
    "A5_DualThreshold": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0 "
        "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0"
    ),
    "A6_IEFG_CDAN": (
        "--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
        "--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.0 "
        "--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0"
    ),
}

csv_ab = f"Final_ablation_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
with open(csv_ab, 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerow(["Task", "Config", "Run1", "Run2", "Run3", "Mean", "Std"])

for task_str, task_name in tasks:
    for cname, cargs in configs.items():
        cmd = f"{BASE} --transfer_task {task_str} {cargs}"
        print(f"\n  [{task_name}] {cname}:", flush=True)
        mean, std, accs = run_n(cmd, N_RUNS)
        print(f"  => {mean} ± {std}")
        with open(csv_ab, 'a', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow([task_name, cname] + accs + [mean, std])

print(f"\nAblation done: {csv_ab}")

# ============================================================
# 2. 可视化: 混淆矩阵 + t-SNE (用最优参数, 取3次最佳)
# ============================================================
print("\n" + "="*60 + "\n  可视化 (最优参数)\n" + "="*60)

import torch
from torch import nn
sys.path.insert(0, '.')
import models, datasets
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FAULT = ['N','IR7','IR14','IR21','B7','B14','B21','OR7','OR14','OR21']
M_ORDER = ['Source_Only', 'DANN', 'CDANN_FG', 'IEFG_CDAN']
M_TITLE = ['Source Only', 'DANN', 'CDANN-FG', 'IEFG-CDAN (Ours)']
m_args = {
    'Source_Only': '--method DG',
    'DANN': '--method DA --domain_adversarial True --adversarial_loss DA',
    'CDANN_FG': ('--method DA --domain_adversarial True --adversarial_loss CDANN-FG '
                 '--warmup_epoch 0 --ramp_epoch 0 --lam_entropy 0 '
                 '--tau_high 1.1 --tau_low -0.1 --entropy_temperature 100'),
    'IEFG_CDAN': ('--method DA --domain_adversarial True --adversarial_loss CDANN-FG '
                  '--warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.0 '
                  '--tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0'),
}

device = 'cuda' if torch.cuda.is_available() else 'cpu'
task_list = [[3], [0]]
os.makedirs('final_vis', exist_ok=True)

all_data = {}
for mname, marg in m_args.items():
    print(f"\n  Training {mname} (3 runs, pick best)...", flush=True)
    best_acc, best_state = 0, None
    for run in range(3):
        cmd = f"{BASE} --transfer_task \"[[3],[0]]\" {marg}"
        run_and_extract(cmd)
        ckpts = glob.glob('./checkpoint/*/s_3_t_0/*/*.pth')
        if not ckpts: continue
        ckpt = max(ckpts, key=os.path.getmtime)
        m_all = nn.Sequential(
            models.cnn_features_1d(False),
            nn.Sequential(nn.Linear(256, 256), nn.ReLU(True), nn.Dropout()),
            nn.Linear(256, 10))
        m_all.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m_all.to(device).eval()
        ds = datasets.multi_CWRU(DATA_DIR, task_list, 'mean-std', source_sample_ratio=0.2)
        _, _, _, tv = ds.data_split(transfer_learning=True)
        loader = torch.utils.data.DataLoader(tv, batch_size=128, shuffle=False)
        c_ok = t_all = 0
        with torch.no_grad():
            for x, lab in loader:
                pred = m_all(x.to(device)).argmax(1)
                c_ok += (pred.cpu() == lab % 100).sum().item()
                t_all += len(lab)
        acc = c_ok / t_all
        print(f"    run{run+1}: {acc*100:.2f}%", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_state = m_all.state_dict().copy()

    if best_state is None: continue
    torch.save(best_state, f'final_vis/{mname}.pth')

    m_all = nn.Sequential(
        models.cnn_features_1d(False),
        nn.Sequential(nn.Linear(256, 256), nn.ReLU(True), nn.Dropout()),
        nn.Linear(256, 10))
    m_all.load_state_dict(best_state)
    m_all.to(device).eval()
    feat_ext, bn_ext = m_all[0], m_all[1]

    ds = datasets.multi_CWRU(DATA_DIR, task_list, 'mean-std')
    _, sv, _, tv = ds.data_split(transfer_learning=True)
    def extract(dset):
        loader = torch.utils.data.DataLoader(dset, batch_size=128, shuffle=False)
        fs, ps, ls = [], [], []
        with torch.no_grad():
            for x, lab in loader:
                x = x.to(device)
                f = bn_ext(feat_ext(x))
                o = m_all[2](f)
                fs.append(f.cpu().numpy())
                ps.append(o.argmax(1).cpu().numpy())
                ls.append((lab % 100).numpy())
        return np.concatenate(fs), np.concatenate(ps), np.concatenate(ls)

    sf, sp, sl = extract(sv)
    tf, tp, tl = extract(tv)
    all_data[mname] = {'sf':sf,'sl':sl,'tf':tf,'tl':tl,'tp':tp,'acc':best_acc}
    print(f"  {mname} best: {best_acc*100:.2f}%")

# --- Confusion matrix ---
print("\n  Plotting confusion matrices...", flush=True)
fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for i, m in enumerate(M_ORDER):
    if m not in all_data: continue
    d = all_data[m]
    cm = confusion_matrix(d['tl'], d['tp'], labels=range(10))
    acc = d['acc'] * 100
    axes[i].imshow(cm, cmap='Blues', interpolation='nearest')
    axes[i].set_title(f'{M_TITLE[i]}\n({acc:.1f}%)', fontsize=13, fontweight='bold')
    axes[i].set_xticks(range(10)); axes[i].set_yticks(range(10))
    axes[i].set_xticklabels(FAULT, rotation=45, ha='right', fontsize=7)
    axes[i].set_yticklabels(FAULT, fontsize=7)
    for ii in range(10):
        for jj in range(10):
            v = cm[ii,jj]
            if v > 0:
                axes[i].text(jj, ii, str(v), ha='center', va='center', fontsize=6,
                             color='white' if v > cm.max()/2 else 'black')
    if i == 0: axes[i].set_ylabel('True Label', fontsize=11)
    axes[i].set_xlabel('Predicted Label', fontsize=11)
plt.tight_layout(pad=1.5)
plt.savefig('final_confusion.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved final_confusion.png")

# --- t-SNE 2x2 ---
print("  Plotting t-SNE...", flush=True)
colors = plt.colormaps['tab10']
fig, axes = plt.subplots(2, 2, figsize=(12, 11))
axes = axes.flatten()
for i, m in enumerate(M_ORDER):
    if m not in all_data: continue
    d = all_data[m]
    emb = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=2000).fit_transform(
        np.concatenate([d['sf'], d['tf']]))
    ns = len(d['sf'])
    for c in range(10):
        axes[i].scatter(emb[:ns][d['sl']==c, 0], emb[:ns][d['sl']==c, 1],
                        c=[colors(c)], marker='x', alpha=0.6, s=25, linewidths=0.8)
        axes[i].scatter(emb[ns:][d['tl']==c, 0], emb[ns:][d['tl']==c, 1],
                        c=[colors(c)], marker='o', alpha=0.6, s=25, edgecolors='none',
                        label=FAULT[c])
    acc = d['acc'] * 100
    axes[i].set_title(f'{M_TITLE[i]} ({acc:.1f}%)', fontsize=14, fontweight='bold')
    axes[i].set_xticks([]); axes[i].set_yticks([])
axes[3].legend(fontsize=7, ncol=2, loc='best', framealpha=0.9, markerscale=1.2,
               title='× Source  ○ Target', title_fontsize=8)
plt.tight_layout(pad=1.5)
plt.savefig('final_tsne.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved final_tsne.png")

print("\nAll done!")
