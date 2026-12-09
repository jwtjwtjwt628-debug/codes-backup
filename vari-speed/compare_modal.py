import os
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, Dataset
import time
import random
import numpy as np
import pandas as pd

# 解决 Matplotlib 中文显示问题
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# ================= 配置参数 =================
IMAGE_DATA_DIR = './dataset_image'  # 你的 2D CWT 图像路径
RAW_DATA_DIR = './raw_data'         # 👈 你的 1D .mat 原始信号路径
BATCH_SIZE = 8
EPOCHS = 10
LR = 0.0001
SAMPLES_PER_CLASS = 50 # 小样本截断数量

# 仅跑最难的跨工况任务 A -> D 进行模态验证
TASKS_TO_RUN = [('A', 'D')] 
# ============================================

# =====================================================================
# 🌟 第一部分：工业级 1D 数据加载器 (全内存缓存 + 动态滑窗)
# =====================================================================

class RawSignalDataset1D(Dataset):
    def __init__(self, root_dir, segment_length=4096):
        """
        segment_length=4096: 由于采样率高达 200kHz，取 4096 个点约等于 0.02秒，
        足以包含高频冲击特征，同时不会给一维卷积带来过大计算压力。
        """
        super().__init__()
        self.root_dir = root_dir
        self.segment_length = segment_length
        self.samples = []
        self.data_cache = {} # 核心机制：防止 I/O 瓶颈的内存缓存

        # 🚨 极其致命的细节：1D 的类别索引必须与 ImageFolder(2D) 默认的字母顺序绝对一致！
        # 否则 1D 网络预测的 "0" 和 2D 网络预测的 "0" 代表不同故障，对比将彻底失效。
        self.classes = ['Ball', 'Combined', 'Healthy', 'Inner_Race', 'Outer_Race']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # 文件名前缀到标准类别的映射
        self.prefix_to_class = {
            'B': 'Ball',
            'C': 'Combined',
            'H': 'Healthy',
            'I': 'Inner_Race',
            'O': 'Outer_Race'
        }

        print("⏳ 正在将 1D .mat 原始数据载入内存并进行滑窗切分 (约需十几秒)...")
        
        for file in os.listdir(root_dir):
            if not file.endswith('.mat'):
                continue
            
            parts = file.split('-') # 例如 ['B', 'A', '1.mat']
            if len(parts) < 3:
                continue
                
            fault_code = parts[0]
            if fault_code not in self.prefix_to_class:
                continue
                
            class_name = self.prefix_to_class[fault_code]
            label_idx = self.class_to_idx[class_name]
            file_path = os.path.join(root_dir, file)
            
            # --- 极限优化：全量吸入内存 ---
            try:
                mat_data = sio.loadmat(file_path)
                # 提取 Channel_1 (振动信号)，展平并转为 float32 极大地节省内存
                signal = mat_data['Channel_1'].flatten().astype(np.float32)
                self.data_cache[file_path] = signal
                
                total_points = len(signal)
                # 滑窗切分：把 2,000,000 个点切成多个 4096 的小段
                # 步长设为 segment_length，互不重叠
                for start_idx in range(0, total_points - segment_length, segment_length):
                     self.samples.append((file_path, label_idx, start_idx))
            except Exception as e:
                print(f"读取文件 {file} 时发生错误: {e}")

        print(f"✅ 1D 数据装载完毕！共解析出 {len(self.samples)} 个高频数据切片！")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label, start_idx = self.samples[idx]
        
        # O(1) 极速从内存中获取全量信号
        full_signal = self.data_cache[file_path]
        
        # 截取对应片段
        segment = full_signal[start_idx : start_idx + self.segment_length]
        
        # 转换为 Tensor，形状 [1, 4096] (1通道，满足 1D CNN 和 STFT 的输入要求)
        segment_tensor = torch.tensor(segment, dtype=torch.float32).unsqueeze(0)
        return segment_tensor, label

# =====================================================================
# 🌟 第二部分：三种核心网络架构的定义
# =====================================================================

class CNN1D(nn.Module):
    """纯一维卷积网络 (验证一维时序提取能力)"""
    def __init__(self, num_classes=5):
        super(CNN1D, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=64, stride=8, padding=28),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(16, 32, kernel_size=16, stride=2, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1) # 强行池化到1，不管输入序列多长都能自适应
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class ResNet18_STFT(nn.Module):
    """内置 STFT 变换的 2D ResNet (验证短时傅里叶变换的分辨率局限)"""
    def __init__(self, num_classes=5):
        super(ResNet18_STFT, self).__init__()
        # 实时 STFT 变换层
        self.stft = torchaudio.transforms.Spectrogram(
            n_fft=2048, win_length=2048, hop_length=512, power=2.0
        )
        
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # 强行修改第一层卷积来接收 STFT 出来的 1 通道能量图！
        original_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone.conv1.weight.data = original_conv1.weight.data.sum(dim=1, keepdim=True) / 3.0
        
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        x = self.stft(x) 
        x = torch.log(x + 1e-6) # 防止对数零报错
        x = self.backbone(x)
        return x

def get_resnet_cwt(num_classes=5):
    """你的常规 2D CWT ResNet"""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

# =====================================================================
# 🌟 第三部分：高度集成的训练引擎
# =====================================================================

def train_eval_model(model_name, model, train_loader, val_loader, device):
    print(f"\n--- ⚡ 正在启动模型: {model_name} ---")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        correct_train, total_train = 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_acc = 100 * correct_train / total_train

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_acc = 100 * correct_val / total_val
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
    return best_val_acc

def create_subset_loaders(dataset, src, tgt, is_1d=False):
    """带有物理隔离与小样本截断的 Loader 生成器"""
    raw_train_indices = []
    val_indices = []
    
    for idx in range(len(dataset)):
        # dataset.samples[idx][0] 恰好都是存储文件路径的位置 (1D 和 2D 都是)
        path = dataset.samples[idx][0] 
        filename = os.path.basename(path)
        
        if src == tgt:
            if f"-{src}-1" in filename or f"-{src}-2" in filename:
                raw_train_indices.append(idx)
            elif f"-{src}-3" in filename:
                val_indices.append(idx)
        else:
            if f"-{src}-" in filename:
                raw_train_indices.append(idx)
            elif f"-{tgt}-" in filename:
                val_indices.append(idx)

    class_indices_dict = {i: [] for i in range(5)}
    for idx in raw_train_indices:
        label = dataset.samples[idx][1] 
        class_indices_dict[label].append(idx)
    
    train_indices = []
    for label, indices in class_indices_dict.items():
        sample_num = min(SAMPLES_PER_CLASS, len(indices))
        random.seed(42) 
        train_indices.extend(random.sample(indices, sample_num))

    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 多模态表征极限消融对比启动！计算设备: {device}\n")

    # 1. 挂载 1D 原始序列数据 
    dataset_1d_raw = RawSignalDataset1D(root_dir=RAW_DATA_DIR)

    # 2. 挂载 2D CWT 图片数据
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_2d_cwt = datasets.ImageFolder(root=IMAGE_DATA_DIR, transform=transform)

    results = {
        "1D CNN (Raw Signal)": [],
        "2D ResNet18 (STFT)": [],
        "2D ResNet18 (CWT)": []
    }
    task_names = []

    for src, tgt in TASKS_TO_RUN:
        task_name = f"{src} -> {tgt}"
        task_names.append(task_name)
        print(f"\n==============================================")
        print(f"🌟 激战区：跨工况与小样本双重挑战 [{task_name}]")
        print(f"==============================================")

        train_loader_1d, val_loader_1d = create_subset_loaders(dataset_1d_raw, src, tgt, is_1d=True)
        train_loader_2d, val_loader_2d = create_subset_loaders(dataset_2d_cwt, src, tgt, is_1d=False)

        # 选手一：1D CNN
        model_1d = CNN1D(num_classes=5)
        acc_1d = train_eval_model("1D CNN (Raw Signal)", model_1d, train_loader_1d, val_loader_1d, device)
        results["1D CNN (Raw Signal)"].append(acc_1d)

        # 选手二：2D ResNet + STFT
        model_stft = ResNet18_STFT(num_classes=5)
        acc_stft = train_eval_model("2D ResNet18 (STFT)", model_stft, train_loader_1d, val_loader_1d, device)
        results["2D ResNet18 (STFT)"].append(acc_stft)

        # 选手三：2D ResNet + CWT
        model_cwt = get_resnet_cwt(num_classes=5)
        acc_cwt = train_eval_model("2D ResNet18 (CWT)", model_cwt, train_loader_2d, val_loader_2d, device)
        results["2D ResNet18 (CWT)"].append(acc_cwt)

    # 打印对比结果大表
    df_results = pd.DataFrame(results, index=task_names)
    print("\n\n" + "*"*80)
    print("🏆 视觉化表征与解码消融对比实验结果汇总 (准确率 %)")
    print("*"*80)
    print(df_results.to_markdown())
    print("*"*80)
    
    df_results.to_csv("Modality_Ablation_Results.csv")
    print("📁 结果已保存为 'Modality_Ablation_Results.csv'")

if __name__ == '__main__':
    main()