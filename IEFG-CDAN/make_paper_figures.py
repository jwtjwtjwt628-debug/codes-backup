#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
生成 IEFG-CDAN 小论文缺失的原理图 (可复现, 可调参):
  fig_weight_compare   : Boltzmann 熵权重 vs CDAN+E 的 (1+e^{-H}) —— 论证区分度
  fig_dual_threshold   : 双阈值鲁棒过滤 w_thresh(max_prob) + 组合权重
  fig_curriculum       : 课程式渐进门控 α(epoch) 调度
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 注册系统中支持中文的字体(Droid Sans Fallback)
_cjk_path = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
fm.fontManager.addfont(_cjk_path)
_cjk = fm.FontProperties(fname=_cjk_path).get_name()

plt.rcParams.update({
    'font.family': _cjk, 'font.size': 11, 'axes.labelsize': 12, 'legend.fontsize': 10,
    'axes.linewidth': 1.0, 'lines.linewidth': 2.0,
    'figure.dpi': 300, 'savefig.bbox': 'tight',
    'axes.unicode_minus': False,
})
C = {'h': '#1f77b4', 'm': '#d62728', 'g': '#2ca02c', 'o': '#ff7f0e', 'k': '#444444'}

# ----------------------------------------------------------------------
# Fig (xy): 熵权重对比
# ----------------------------------------------------------------------
H = np.linspace(0, 1, 200)
boltz05 = np.exp(-H / 0.5)
boltz10 = np.exp(-H / 1.0)
boltz20 = np.exp(-H / 2.0)
cdan_e  = 1 + np.exp(-H)
cdan_e_n = (cdan_e - cdan_e.min()) / (cdan_e.max() - cdan_e.min())

fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.plot(H, boltz10, color=C['h'], label=r'Boltzmann $e^{-H/T}$, $T{=}1.0$ (Ours)')
ax.plot(H, boltz05, color=C['o'], linestyle='--', label=r'Boltzmann $e^{-H/T}$, $T{=}0.5$')
ax.plot(H, boltz20, color=C['g'], linestyle=':',  label=r'Boltzmann $e^{-H/T}$, $T{=}2.0$')
ax.plot(H, cdan_e_n, color=C['m'], linestyle='-.', label=r'CDAN+E $1{+}e^{-H}$ (normalized)')
ax.axvspan(0, 0.25, color=C['g'], alpha=0.06)
ax.axvspan(0.75, 1.0, color=C['m'], alpha=0.06)
ax.annotate('High-confidence\n(lead alignment)', xy=(0.04, 0.80), fontsize=8, color=C['g'])
ax.annotate('Low-confidence\n(suppressed)', xy=(0.77, 0.80), fontsize=8, color=C['m'])
ax.set_xlabel(r'Normalized entropy $H$ (0=certain, 1=max uncertain)')
ax.set_ylabel(r'Entropy weight $w_{ent}$')
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
ax.legend(loc='upper right', framealpha=0.95)
ax.grid(alpha=0.25)
ax.set_title('(a) Entropy weight curves', fontsize=12, fontweight='bold')
plt.savefig('figures/fig_weight_compare.png')
plt.close()
print('saved fig_weight_compare.png')

# ----------------------------------------------------------------------
# Fig (xy): 双阈值门控
# ----------------------------------------------------------------------
m = np.linspace(0, 1, 300)
tau_low, tau_high = 0.5, 0.8
w_thresh = np.where(m >= tau_high, 1.0,
            np.where(m >= tau_low, (m - tau_low)/(tau_high - tau_low + 1e-8), 0.0))
w_ent = np.exp(-0.3/1.0)
w_comb = w_ent * w_thresh

fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.plot(m, w_thresh, color=C['h'], label=r'Dual-threshold $w_{thresh}(m)$ (soft+hard)')
ax.plot(m, w_comb, color=C['m'], linestyle='--', label=r'Combined $w{=}w_{ent}{\cdot}w_{thresh}$')
ax.axvline(tau_low, color=C['m'], linestyle=':', alpha=0.6)
ax.axvline(tau_high, color=C['g'], linestyle=':', alpha=0.6)
ax.text(tau_low, 0.06, r'$\tau_{low}{=}0.5$', ha='center', fontsize=9, color=C['m'])
ax.text(tau_high, 0.06, r'$\tau_{high}{=}0.8$', ha='center', fontsize=9, color=C['g'])
ax.annotate('Blocked\n(very low conf.)', xy=(0.22, 0.5), ha='center', fontsize=8, color=C['m'])
ax.annotate('Linear transition', xy=(0.65, 0.5), ha='center', fontsize=8, color=C['k'])
ax.annotate('Full', xy=(0.90, 0.5), ha='center', fontsize=8, color=C['g'])
ax.set_xlabel(r'Max prediction probability $m=\max(\mathbf{p})$')
ax.set_ylabel('Weight')
ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.05)
ax.legend(loc='upper left', framealpha=0.95)
ax.grid(alpha=0.25)
ax.set_title('(b) Dual-threshold filtering', fontsize=12, fontweight='bold')
plt.savefig('figures/fig_dual_threshold.png')
plt.close()
print('saved fig_dual_threshold.png')

# ----------------------------------------------------------------------
# Fig (xy): 渐进门控调度
# ----------------------------------------------------------------------
middle, warmup, ramp, max_ep = 50, 10, 20, 200
ep = np.arange(0, max_ep+1)
alpha = np.zeros_like(ep, dtype=float)
for i, e in enumerate(ep):
    t = e - middle
    if t < 0:
        alpha[i] = -0.02
    elif t < warmup:
        alpha[i] = 0.0
    elif t < warmup + ramp:
        alpha[i] = (t - warmup) / ramp
    else:
        alpha[i] = 1.0

fig, ax = plt.subplots(figsize=(6.0, 3.4))
ax.fill_between(ep, 0, 1, where=(ep < middle), color=C['o'], alpha=0.08, label='Stage1: source pre-train (cls only)')
ax.fill_between(ep, 0, 1, where=(ep >= middle) & (ep < middle+warmup), color=C['g'], alpha=0.12, label='Warm-up: global-only alignment')
ax.fill_between(ep, 0, 1, where=(ep >= middle+warmup) & (ep < middle+warmup+ramp), color=C['h'], alpha=0.12, label='Ramp: global→fine-grained')
ax.fill_between(ep, 0, 1, where=(ep >= middle+warmup+ramp), color=C['m'], alpha=0.10, label='Stable: full fine-grained')
ax.plot(ep, alpha, color=C['k'], linewidth=2.2, label=r'Fine-grained weight $\alpha$(epoch)')
ax.axhline(0, color='gray', linewidth=0.6)
ax.set_xlabel('Epoch')
ax.set_ylabel(r'Fine-grained alignment weight $\alpha$')
ax.set_xlim(0, max_ep); ax.set_ylim(-0.08, 1.05)
ax.set_yticks([0, 0.5, 1.0])
ax.set_xticks([0, 50, 60, 80, 100, 150, 200])
ax.legend(loc='center right', framealpha=0.95, fontsize=8.5, ncol=1)
ax.grid(alpha=0.25, axis='y')
ax.set_title('(c) Progressive gating schedule', fontsize=12, fontweight='bold')
plt.savefig('figures/fig_curriculum.png')
plt.close()
print('saved fig_curriculum.png')
print('\nAll figures done.')
