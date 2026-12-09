# PU (Paderborn) 数据集接入说明

> 第二个数据集：用于验证 IEFG-CDAN 在非 CWRU 数据集上的有效性。
> PU 比 CWRU 更难（真实损伤轴承、64kHz、多转速/径向力组合），基线通常不会饱和，能拉开方法差距。

## 1. 下载

官方地址：<https://groups.uni-paderborn.de/kat/BearingDataCenter/>

进入 **"Artificially damaged bearings"** 区块，下载下列轴承在各工况下的全部 `.mat` 文件（每个 bearing × 每个工况 有 20 次重复实验）：

### 需要的 6 个轴承（6 类）

| 类号 | bearing id | 故障类型 |
|------|-----------|---------|
| 0 | K001 | Normal（健康） |
| 1 | K002 | 外圈故障(OR, 人工) |
| 2 | K003 | 内圈故障(IR, 人工) |
| 3 | K004 | 滚动体故障(RE/Ball, 人工) |
| 4 | K005 | 内圈故障(IR, 人工, 二级) |
| 5 | K006 | 外圈故障(OR, 人工, 二级) |

> 仅需人工损伤组（K001–K006）。真实损伤组（KI/KA 系列）本试用不使用。
> 类号→故障类型命名以 PU 官方 README 为准；加载器只依赖“1 bearing = 1 类”的对应关系。

### 4 个工况域（文件名前缀）

| 域号 | 文件名前缀 | 转速/力矩/径向力 |
|------|-----------|-----------------|
| 0 | `N15_M07_F10` | 1500 rpm / 0.7 Nm / 1000 N |
| 1 | `N15_M07_F04` | 1500 rpm / 0.7 Nm / 400 N |
| 2 | `N15_M04_F10` | 1500 rpm / 0.4 Nm / 1000 N |
| 3 | `N09_M07_F10` | 900 rpm / 0.7 Nm / 1000 N |

每个文件名形如 `N09_M07_F10_K001_1.mat`（`<前缀>_<bearing>_<run>.mat`）。

## 2. 目录约定

所有 `.mat` **平铺**放进一个目录（默认项目根目录下 `./PU/`）：

```
IEFG-CDAN/
├── PU/
│   ├── N09_M07_F10_K001_1.mat
│   ├── N09_M07_F10_K001_2.mat
│   ├── ...
│   ├── N15_M07_F10_K006_20.mat
│   └── ...
├── datasets/PU.py        ← 已写好
├── run_pu_trial.py       ← 已写好
└── train_advanced.py
```

> 加载器默认每个轴承只取前 5 次重复实验（`max_runs_per_bearing=5`，单域样本量与 CWRU 相当）。
> 想用全部 20 次，改 `datasets/PU.py` 顶部的 `max_runs_per_bearing = 20`。

## 3. 跑试用实验

```bash
cd IEFG-CDAN
python run_pu_trial.py                 # 5 方法 × 2 任务(3->0, 0->3) × 3 次
python run_pu_trial.py --task 30       # 只跑 3->0（最大域偏移）
python run_pu_trial.py --runs 5        # 补到 5 次重复
python run_pu_trial.py --epoch 150     # 快速试跑可降轮次
```

结果写入 `PU_trial_<时间戳>.csv`，并在终端打印汇总表。

单次训练命令（手动调参用）：

```bash
python train_advanced.py \
  --data_name multi_PU --data_dir ./PU \
  --transfer_task "[[3],[0]]" \
  --batch_size 32 --max_epoch 200 --source_sample_ratio 0.2 \
  --num_discriminators 6 \
  --domain_adversarial True --adversarial_loss CDANN-FG \
  --warmup_epoch 10 --ramp_epoch 20 --lam_entropy 0.1 \
  --tau_high 0.8 --tau_low 0.5 --entropy_temperature 1.0 --print_step 50
```

## 4. 与 CWRU 的关键差异

| 项 | CWRU | PU |
|----|------|-----|
| 采样率 | 12 kHz | 64 kHz |
| 段长 | 1024 (≈85ms) | 2048 (≈32ms) |
| 类别数 | 10 | 6 |
| 工况域 | 4 (0/1/2/3 HP, 转速相近) | 4 (转速/力矩/力组合, 偏移更大) |
| `--num_discriminators` | 10 | **6**（必须改） |

骨干网络 `cnn_features_1d` 含 `AdaptiveMaxPool1d(4)`，对输入长度不敏感，**无需改架构**即可同时用于两个数据集——这本身就是“方法跨数据集泛化”的论据。

## 5. 预期与判读

- **PU 更难**：基线 Source Only / DANN 预计明显低于 CWRU（不会再 99%+ 饱和），方法差距应更显著。
- **IEFG-CDAN 应领先**：在大域偏移任务 `3→0`（900→1500rpm）上，IEFG-CDAN 应优于 CDAN 与 CDAN+E；尤其 CDAN+E 若仍不如 CDAN，则与 CWRU 的结论一致（“无脑熵加权有害，需配合渐进门控+双阈值”）。
- **若 IEFG-CDAN 未领先**：先看是否 PU 上伪标签噪声没那么严重（源域 20% 在 PU 上也许够用），可进一步把 `--source_sample_ratio` 降到 0.1 或加 `--noise_sigma` 制造更稀缺/更噪场景，制造 IEFG-CDAN 能发挥优势的条件。
