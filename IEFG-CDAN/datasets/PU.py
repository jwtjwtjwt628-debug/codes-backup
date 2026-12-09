#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
Paderborn University (KAT-DataCenter) 轴承振动数据集 —— 多工况域加载器
================================================================================
接口与 datasets/multi_CWRU.py 完全一致，可无缝接入 IEFG-CDAN 训练流程。

【数据集】
  - 采样率 64 kHz（CWRU 为 12 kHz，骨干网络含 AdaptiveMaxPool 对长度不敏感，
    故可直接复用 cnn_features_1d，无需改架构）。
  - 4 个工况域（由转速/力矩/径向力组合定义，对应文件名前缀）：
      域0  N15_M07_F10  (1500 rpm, 0.7 Nm, 1000 N)
      域1  N15_M07_F04  (1500 rpm, 0.7 Nm,  400 N)
      域2  N15_M04_F10  (1500 rpm, 0.4 Nm, 1000 N)
      域3  N09_M07_F10  ( 900 rpm, 0.7 Nm, 1000 N)   ← 转速/力矩变化最大，域偏移最强
  - 6 类健康状态（人工损伤组 bearings，1 个 bearing = 1 类）：
      类0  K001  Normal(健康)
      类1  K002  外圈故障(人工, OR)
      类2  K003  内圈故障(人工, IR)
      类3  K004  滚动体故障(人工, RE/Ball)
      类4  K005  内圈故障(人工, 二级)
      类5  K006  外圈故障(人工, 二级)
    > 注: 上述 K005/K006 的故障类型命名以 PU 官方 README 为准，加载器只依赖
      “1 个 bearing = 1 类” 的对应关系，类型名仅供人读，不影响训练。

【目录约定】所有 .mat 文件平铺放在同一目录，文件名形如:
      N09_M07_F10_K001_1.mat   (<条件前缀>_<bearing>_<run>.mat)
  每个 (条件, bearing) 有 20 次重复实验(run 1..20)。默认只取前 max_runs_per_bearing
  次，以控制单域样本量与 CWRU 相当（可调）。

【标签编码】沿用 CWRU 约定: 域号*100 + 类号  (如 域3 类2 = 302)
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from datasets.SequenceDatasets import dataset
from datasets.sequence_aug import *
from tqdm import tqdm

# ----------------------------- 可配置项 -----------------------------
signal_size = 2048            # 单样本点数; 2048@64kHz≈32ms, 捕获多个故障周期
max_runs_per_bearing = 5      # 每个轴承取多少次重复实验(1..20), 5 次量级与 CWRU 相当

# 工况域: 域号 -> 文件名条件前缀
CONDITIONS = {
    0: "N15_M07_F10",
    1: "N15_M07_F04",
    2: "N15_M04_F10",
    3: "N09_M07_F10",
}

# 6 类: 类号 -> bearing id
BEARINGS = ["K001", "K002", "K003", "K004", "K005", "K006"]
FAULT_NAMES = ["Normal", "OR", "IR", "RE", "IR-2", "OR-2"]  # 仅供可视化/文档

label = list(range(len(BEARINGS)))  # [0,1,2,3,4,5]


def _collect_numeric(arr, out):
    """递归遍历(可能嵌套的结构体/对象数组), 收集所有数值子数组到 out。"""
    arr = np.asarray(arr)
    # 结构体数组(dmat), 含 named fields -> 递归每个 field
    if arr.dtype.names is not None:
        for n in arr.dtype.names:
            try:
                _collect_numeric(arr[n], out)
            except Exception:
                pass
        return
    # 对象数组 -> 逐元素递归(可能是嵌套的数组或结构体)
    if arr.dtype == object:
        for item in arr.flat:
            try:
                _collect_numeric(item, out)
            except Exception:
                pass
        return
    # 数值数组 -> 收集(至少 1 个维度的长度 >1 才像信号)
    if np.issubdtype(arr.dtype, np.number) and arr.size > 1:
        out.append(np.asarray(arr, dtype=np.float64))


def _load_signal(filename):
    """读取一个 PU .mat 文件, 返回形状 (N,1) 的一维振动信号(列向量)。

    PU .mat 含结构体 Y, 信号通常在 mat['Y'][0,0]['Y'] (形状 N×1)。本函数递归遍历
    整个 mat, 取最长的数值数组作为信号, 不依赖具体字段名/嵌套层级, 兜底各种变体。
    """
    mat = loadmat(filename)
    candidates = []
    for key in mat.keys():
        if key.startswith('__'):
            continue
        try:
            _collect_numeric(mat[key], candidates)
        except Exception:
            pass
    if not candidates:
        raise ValueError(f"无法从 {filename} 读取振动信号, 文件变量: {list(mat.keys())}")
    # 选最长的一维信号; 多维则 flatten, 但排除明显是 1×N 标量参数的小数组
    best = max(candidates, key=lambda a: a.size)
    fl = np.asarray(best, dtype=np.float64).reshape(-1, 1)
    return fl


def get_files(root, N):
    '''
    构建指定工况域的样本列表.
    root: .mat 文件所在目录
    N:    要加载的域号列表, 如 [3] 或 [0,1,2]
    返回 [data, lab], lab 编码 = 域号*100 + 类号
    '''
    data, lab = [], []
    for k, domain in enumerate(N):
        cond = CONDITIONS[domain]
        for cls, bearing in enumerate(BEARINGS):
            pattern = os.path.join(root, f"{cond}_{bearing}_*.mat")
            files = sorted(glob.glob(pattern))
            if not files:
                # 兼容用户目录里可能没有下划线分隔或大小写不同的情况
                files = sorted(glob.glob(os.path.join(root, f"{cond}_{bearing}*.mat")))
            if not files:
                raise FileNotFoundError(
                    f"找不到 {cond}_{bearing}_*.mat，请确认 {root} 下数据齐全(域{domain}/类{cls})")
            files = files[:max_runs_per_bearing]
            for fn in tqdm(files, desc=f"域{domain}({cond}) {bearing}"):
                fl = _load_signal(fn)
                start, end = 0, signal_size
                while end <= fl.shape[0]:
                    data.append(fl[start:end].copy())
                    lab.append(domain * 100 + cls)
                    start += signal_size
                    end += signal_size
    return [data, lab]


class PU(object):
    num_classes = len(BEARINGS)   # 6
    inputchannel = 1

    def __init__(self, data_dir, transfer_task, normlizetype="0-1",
                 source_sample_ratio=1.0, noise_sigma=0.0, noise_scope="train"):
        self.data_dir = data_dir
        self.source_N = transfer_task[0]
        print('self.source_N', self.source_N)
        self.target_N = transfer_task[1]
        self.normlizetype = normlizetype
        self.source_sample_ratio = source_sample_ratio
        self.noise_sigma = noise_sigma

        train_transforms = [Reshape(), Normalize(self.normlizetype)]
        if noise_sigma > 0:
            train_transforms.append(AddGaussian(sigma=noise_sigma))
        train_transforms.append(Retype())

        val_transforms = [Reshape(), Normalize(self.normlizetype)]
        if noise_sigma > 0 and noise_scope == "all":
            val_transforms.append(AddGaussian(sigma=noise_sigma))
        val_transforms.append(Retype())

        self.data_transforms = {
            'train': Compose(train_transforms),
            'val': Compose(val_transforms),
        }

    def data_split(self, transfer_learning=True):
        if transfer_learning:
            # 源域
            list_data = get_files(self.data_dir, self.source_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            train_pd, val_pd = train_test_split(data_pd, test_size=0.2, random_state=40,
                                                stratify=data_pd["label"])
            if self.source_sample_ratio < 1.0:
                train_pd, _ = train_test_split(train_pd, train_size=self.source_sample_ratio,
                                               random_state=42, stratify=train_pd["label"])
                print(f'[Source sample reduction] Using {len(train_pd)} samples '
                      f'({self.source_sample_ratio*100:.0f}%)')
            source_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            source_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])

            # 目标域
            list_data = get_files(self.data_dir, self.target_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            train_pd, val_pd = train_test_split(data_pd, test_size=0.2, random_state=40,
                                                stratify=data_pd["label"])
            target_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            target_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])
            return source_train, source_val, target_train, target_val
        else:
            list_data = get_files(self.data_dir, self.source_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            train_pd, val_pd = train_test_split(data_pd, test_size=0.2, random_state=40,
                                                stratify=data_pd["label"])
            source_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            source_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])

            list_data = get_files(self.data_dir, self.target_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            target_val = dataset(list_data=data_pd, transform=self.data_transforms['val'])
            return source_train, source_val, target_val
