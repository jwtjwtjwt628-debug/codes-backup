#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
IEFG-CDAN SCI 风格结构示意图 (英文标注, 高DPI)
  fig_overall_arch       : 总体网络架构
  fig_entropy_module     : 信息熵加权 + 双阈值机制子模块
  fig_finegrained_module : 细粒度专属判别器组子模块
  fig_curriculum_module  : 渐进门控训练策略子模块
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

# ---------- 统一样式 ----------
plt.rcParams.update({'font.size': 10, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
C_FE = '#dbe9f6'; C_CL = '#fce4d6'; C_DA = '#e2efda'; C_W = '#fff2cc'
C_L  = '#fde2e2'; C_G = '#ededed'; C_BD = '#444444'
LW = 1.2

def box(ax, x, y, w, h, text, fc=C_G, fs=9, lw=LW, weight='normal', ec=C_BD):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs, fontweight=weight, zorder=5)

def arrow(ax, x1, y1, x2, y2, text='', ls='-', color=C_BD, lw=LW):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text((x1+x2)/2, (y1+y2)/2+0.04, text, ha='center', va='bottom', fontsize=8, color=color)

def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 10); ax.set_ylim(0, h*0.7)
    ax.axis('off')
    return fig, ax

# ======================================================================
# Fig 1: 总体架构
# ======================================================================
fig, ax = plt.subplots(figsize=(11, 7))
ax.set_xlim(0, 11); ax.set_ylim(0, 7); ax.axis('off')

# 输入
box(ax, 0.1, 3.0, 1.0, 0.7, 'Vibration\nsignal x', fc='white', fs=9)
arrow(ax, 1.1, 3.35, 1.5, 3.35)

# 特征提取器
box(ax, 1.5, 2.5, 2.3, 1.7,
    'Feature Extractor $G_f$\n(1D-CNN + SE att.)\n→ 256-D bottleneck f', fc=C_FE, fs=9, weight='bold')

# 分类器
arrow(ax, 3.8, 3.9, 4.3, 5.5)
box(ax, 4.3, 5.2, 1.9, 0.8, 'Classifier $G_y$\n→ softmax $\\mathbf{p}$', fc=C_CL, fs=9, weight='bold')
# 源域分类损失
arrow(ax, 6.2, 5.6, 7.0, 5.6)
box(ax, 7.0, 5.25, 1.2, 0.7, '$\\mathcal{L}_{cls}$\n(source)', fc=C_L, fs=9)

# 判别器分支
# 全局判别器
arrow(ax, 3.8, 3.35, 4.3, 3.35)
box(ax, 4.3, 3.0, 1.5, 0.7, 'GRL', fc='white', fs=8)
arrow(ax, 5.8, 3.35, 6.2, 3.35)
box(ax, 6.2, 3.0, 1.6, 0.7, 'Global Disc.\n$D_g$', fc=C_DA, fs=9)
arrow(ax, 7.8, 3.35, 8.2, 3.35)
box(ax, 8.2, 3.0, 0.8, 0.7, '$\\mathcal{L}_{global}$', fc=C_L, fs=8)

# 细粒度判别器组
arrow(ax, 3.8, 2.9, 4.3, 2.0)
box(ax, 4.3, 1.7, 1.5, 0.7, 'GRL', fc='white', fs=8)
arrow(ax, 5.8, 2.05, 6.2, 2.05)
box(ax, 6.2, 1.6, 1.6, 0.9, 'Fine-Grained Disc.\nGroup $\\{D_k\\}_{k=1}^{K}$', fc=C_DA, fs=9, weight='bold')
arrow(ax, 7.8, 2.05, 8.2, 2.05)
box(ax, 8.2, 1.7, 0.8, 0.7, '$\\mathcal{L}_{fg}$', fc=C_L, fs=8)

# 权重机制 (从 p 引出)
arrow(ax, 5.35, 5.2, 5.35, 4.4)  # p 向下到权重模块
box(ax, 4.4, 3.9, 1.9, 0.5, 'Entropy + Dual-Threshold\nWeighting $w$', fc=C_W, fs=8, weight='bold')
arrow(ax, 5.35, 3.9, 5.35, 2.6)  # w 进入细粒度判别器组 (加权)
ax.text(5.45, 3.2, '$w$ (detach)', fontsize=8, color='#b8860b', ha='left')

# 渐进门控 alpha
box(ax, 6.2, 4.05, 1.6, 0.45, 'Progressive Gating\n$\\alpha$(epoch)', fc=C_W, fs=8, weight='bold')
arrow(ax, 7.0, 4.05, 7.0, 3.7, '1-α')
arrow(ax, 7.4, 4.05, 7.4, 2.5, 'α')

# 总损失
arrow(ax, 9.0, 5.6, 9.6, 5.6)
arrow(ax, 9.0, 3.35, 9.6, 3.35)
arrow(ax, 9.0, 2.05, 9.6, 2.05)
box(ax, 9.6, 3.0, 1.3, 2.7, '$\\mathcal{L}_{total}$\n=\n$\\mathcal{L}_{cls}$\n+\n$\\mathcal{L}_{adv}$\n+\n$\\lambda_{ent}\\mathcal{L}_{ent}$',
    fc=C_L, fs=9, weight='bold')

# 图例
leg = [('#dbe9f6','Feature / Classifier'), ('#e2efda','Discriminator (GRL)'),
       ('#fff2cc','Weighting / Gating'), ('#fde2e2','Loss')]
for i,(c,t) in enumerate(leg):
    ax.add_patch(Rectangle((0.2, 6.2-i*0.32), 0.3, 0.22, fc=c, ec=C_BD, lw=0.8))
    ax.text(0.6, 6.31-i*0.32, t, fontsize=8, va='center')

ax.set_title('Fig. 1. Overall architecture of IEFG-CDAN', fontsize=12, fontweight='bold', pad=8)
plt.savefig('figures/fig_overall_arch.png'); plt.close()
print('saved fig_overall_arch.png')

# ======================================================================
# Fig 2: 信息熵加权 + 双阈值机制
# ======================================================================
fig, ax = plt.subplots(figsize=(9.5, 4.6))
ax.set_xlim(0, 9.5); ax.set_ylim(0, 4.6); ax.axis('off')

box(ax, 0.1, 2.0, 1.3, 0.6, 'softmax $\\mathbf{p}$\n(target)', fc='white', fs=9)
arrow(ax, 1.4, 2.5, 2.0, 3.3)   # 上分支: 熵
arrow(ax, 1.4, 2.1, 2.0, 1.0)   # 下分支: max prob

# 上: 归一化熵 -> Boltzmann
box(ax, 2.0, 3.0, 1.6, 0.7, 'Normalized\nentropy $H$', fc=C_W, fs=9)
arrow(ax, 3.6, 3.35, 4.0, 3.35)
box(ax, 4.0, 3.0, 1.7, 0.7, 'Boltzmann weight\n$w_{ent}=e^{-H/T}$', fc=C_W, fs=9, weight='bold')

# 下: max prob -> 双阈值
box(ax, 2.0, 0.7, 1.6, 0.7, 'Max prob\n$m=\\max(\\mathbf{p})$', fc=C_W, fs=9)
arrow(ax, 3.6, 1.05, 4.0, 1.05)
box(ax, 4.0, 0.7, 1.7, 0.7, 'Dual-threshold\n$w_{thresh}(m)$', fc=C_W, fs=9, weight='bold')

# 三段说明 (右下)
box(ax, 4.0, -0.1, 1.7, 0.6,
    'blocked  |  linear  |  full\n($m<\\tau_{low}$ | mid | $\\geq\\tau_{high}$)', fc='white', fs=7)

# 合并
arrow(ax, 5.7, 3.35, 6.3, 2.6)
arrow(ax, 5.7, 1.05, 6.3, 1.9)
box(ax, 6.3, 1.9, 1.5, 0.9, 'Combined\n$w = w_{ent}\\cdot w_{thresh}$\n(detach)', fc=C_W, fs=9, weight='bold')
arrow(ax, 7.8, 2.35, 8.4, 2.35)
box(ax, 8.4, 1.9, 1.0, 0.9, 'Weight on\n$D_k$ output', fc=C_DA, fs=8)

# 源域注释
ax.text(0.1, 0.2, 'Source samples: $w \\equiv 1$ (always aligned, label reliable)',
        fontsize=8, style='italic', color='#b8860b')
ax.set_title('Fig. 2. Entropy-aware weighting + dual-threshold filtering module',
             fontsize=12, fontweight='bold', pad=8)
plt.savefig('figures/fig_entropy_module.png'); plt.close()
print('saved fig_entropy_module.png')

# ======================================================================
# Fig 3: 细粒度专属判别器组
# ======================================================================
fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.set_xlim(0, 9.5); ax.set_ylim(0, 4.8); ax.axis('off')

box(ax, 0.1, 2.0, 1.1, 0.7, 'Feature $\\mathbf{f}$', fc=C_FE, fs=9)
# GRL
box(ax, 1.6, 2.1, 0.7, 0.5, 'GRL', fc='white', fs=8)

# K 个判别器并排
arrow(ax, 2.3, 2.35, 2.7, 2.35)
disc_x = 2.7; dw = 1.05; gap = 0.15
ks = ['$D_1$', '$D_2$', '$D_3$', '...', '$D_K$']
for i,k in enumerate(ks):
    x = disc_x + i*(dw+gap)
    box(ax, x, 1.9, dw, 0.9, f'{k}\n(256→1024\n→1024→2)', fc=C_DA, fs=8)

# 概率权重 p_k
box(ax, 2.7, 3.5, 5.0, 0.6, 'Class probs $\\mathbf{p}=[p_1,\\dots,p_K]$  ×  combined weight $w$',
    fc=C_W, fs=8)
for i in range(5):
    x = disc_x + i*(dw+gap) + dw/2
    arrow(ax, x, 3.5, x, 2.8, '$p_k w$' if i in (0,2,4) else '', color='#b8860b')

# 求和
sx = disc_x + 5*(dw+gap) + 0.1
arrow(ax, sx-0.1, 2.35, sx+0.2, 2.35)
box(ax, sx+0.2, 1.95, 0.7, 0.8, '$\\Sigma$', fc='white', fs=12, weight='bold')
arrow(ax, sx+0.9, 2.35, sx+1.3, 2.35)
box(ax, sx+1.3, 1.95, 1.4, 0.8,
    '$d_{fg}=\\sum_k p_k w D_k(\\mathbf{f})$\n→ $\\mathcal{L}_{fg}$', fc=C_L, fs=9, weight='bold')

ax.text(0.1, 0.5,
        'Each class $k$ has a dedicated discriminator $D_k$;\n'
        'alignment contribution ∝ how confidently the sample belongs to class $k$ ($p_k$) and overall reliability ($w$).',
        fontsize=8, va='center')
ax.set_title('Fig. 3. Fine-grained per-class discriminator group',
             fontsize=12, fontweight='bold', pad=8)
plt.savefig('figures/fig_finegrained_module.png'); plt.close()
print('saved fig_finegrained_module.png')

# ======================================================================
# Fig 4: 渐进门控训练策略 (结构示意, 非xy曲线)
# ======================================================================
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis('off')

# 时间轴
seg = [(0, 50, '#f2f2f2', 'Stage 1: Source pre-training\n(epoch 0–49)\n$G_f, G_y$ only; $\\mathcal{L}_{cls}$'),
       (50, 60, '#fce4d6', 'Warm-up\n(50–59)\nGlobal only\n$\\alpha=0$'),
       (60, 80, '#fff2cc', 'Ramp\n(60–79)\n$\\alpha:0\\to1$'),
       (80, 200, '#e2efda', 'Stable fine-grained\n(80–199)\n$\\alpha=1$')]
x0, w_total = 0.6, 9.8
def ex(e): return x0 + e/200*w_total
for s,e,c,t in seg:
    ax.add_patch(Rectangle((ex(s), 1.5), ex(e)-ex(s), 0.9, fc=c, ec=C_BD, lw=1.0))
    ax.text((ex(s)+ex(e))/2, 1.95, t, ha='center', va='center', fontsize=8)

# alpha 标注
ax.annotate('', xy=(ex(80), 1.45), xytext=(ex(60), 0.9),
            arrowprops=dict(arrowstyle='-|>', color='#b8860b', lw=1.5))
ax.text(ex(70), 1.05, '$\\alpha$ ramps 0→1', fontsize=8, color='#b8860b', ha='center')
ax.text(ex(90), 1.1, '$\\alpha=1$', fontsize=8, color='#2e7d32', ha='center')
ax.text(ex(55), 1.1, '$\\alpha=0$', fontsize=8, color='#c0392b', ha='center')

# 顶部损失公式
ax.text(5.5, 3.1, r'$\mathcal{L}_{adv}=(1-\alpha)\,\mathcal{L}_{global}+\alpha\,\mathcal{L}_{fg}$',
        ha='center', fontsize=11)
# 轴
ax.annotate('', xy=(x0+w_total+0.1, 1.5), xytext=(x0, 1.5),
            arrowprops=dict(arrowstyle='-|>', color=C_BD, lw=1.2))
ax.text(x0+w_total, 1.62, 'epoch', fontsize=9, ha='right')
for e in [0,50,60,80,200]:
    ax.plot([ex(e),ex(e)],[1.45,1.55],'k-',lw=0.8)
    ax.text(ex(e), 1.35, str(e), fontsize=8, ha='center')

ax.set_title('Fig. 4. Progressive gating strategy (curriculum two-stage training)',
             fontsize=12, fontweight='bold', pad=6)
plt.savefig('figures/fig_curriculum_module.png'); plt.close()
print('saved fig_curriculum_module.png')
print('\nAll structural figures done.')
