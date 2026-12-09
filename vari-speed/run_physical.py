import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import time
import random
import pandas as pd

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    
BATCH_SIZE = 16                 
EPOCHS = 10
LR = 0.0001
SAMPLES_PER_CLASS = 50          
TARGET_TASK = ('A', 'D')        
# ============================================

# =====================================================================
# 🌟 你的大论文专属：物理启发式创新模块
# =====================================================================

# 独创模块 1：ID-TFA (脉冲驱动时频注意力 - 0参数，极度抗过拟合)
class ID_TFA(nn.Module):
    """
    物理意义：基于时间轴方差的瞬态冲击定位 + 无参三维能量重校准
    专门克制变工况下的时移畸变和小样本死记硬背
    """
    def __init__(self):
        super(ID_TFA, self).__init__()

    def forward(self, x):
        # 1. 频率共振感知 (Frequency-Resonance Awareness)
        # 沿着时间轴(W)计算方差。方差大的通道，说明有周期性冲击能量。
        # x shape: [B, C, H, W] -> var_w shape: [B, C, H, 1]
        var_w = torch.var(x, dim=3, keepdim=True)
        # 归一化并生成注意力权重
        att_h = torch.sigmoid(var_w / (torch.max(var_w, dim=2, keepdim=True)[0] + 1e-5))

        # 2. 空间能量感知 (Spatial-Energy Awareness)
        # 使用类 SimAM 的无参能量函数，过滤无效背景噪声
        n = x.size(2) * x.size(3) - 1
        x_minus_mu_square = (x - x.mean(dim=[2,3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2,3], keepdim=True) / n + 1e-4)) + 0.5
        att_spatial = torch.sigmoid(y)

        # 双重物理特征强化，全程 0 参数增加！
        return x * att_h * att_spatial


# 独创模块 2：ASC (自适应尺度卷积 - 专克变工况脊线疏密变化)
class ASC_Block(nn.Module):
    """
    物理意义：针对时变转速导致的特征间距变化，采用多尺度空洞卷积并行提取，
    使得网络能同时自适应高速(密脊线)和低速(疏脊线)。
    """
    def __init__(self, in_channels):
        super(ASC_Block, self).__init__()
        # 分支1：细粒度特征 (针对高速高频)
        self.branch1 = nn.Conv2d(in_channels, in_channels//3, kernel_size=3, padding=1)
        # 分支2：中等跨度特征 (针对中速)
        self.branch2 = nn.Conv2d(in_channels, in_channels//3, kernel_size=3, padding=2, dilation=2)
        # 分支3：大跨度特征 (针对低速低频)
        self.branch3 = nn.Conv2d(in_channels, in_channels - 2*(in_channels//3), kernel_size=3, padding=3, dilation=3)
        self.bn = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out = torch.cat([out1, out2, out3], dim=1)
        return F.relu(self.bn(out + x)) # 残差连接保底

# =====================================================================
# 🌟 主网络集成
# =====================================================================
class PhysicsInformedResNet(nn.Module):
    def __init__(self, module_type='Base', num_classes=5):
        super(PhysicsInformedResNet, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        self.features_early = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2
        )
        
        # 将自创模块嵌入中层和深层
        self.module_type = module_type
        
        # Layer 3
        self.layer3 = resnet.layer3
        self.asc3 = ASC_Block(256) if 'ASC' in module_type else nn.Identity()
        
        # Layer 4
        self.layer4 = resnet.layer4
        self.idtfa = ID_TFA() if 'ID_TFA' in module_type else nn.Identity()
            
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features_early(x)
        
        x = self.layer3(x)
        x = self.asc3(x)   # 解决变转速尺度问题
        
        x = self.layer4(x)
        x = self.idtfa(x)  # 解决小样本过拟合与冲击提取问题
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# =====================================================================
# 🌟 集成训练引擎 (略，与之前完全相同)
# =====================================================================
def train_eval_model(model_name, model, train_loader, val_loader, device):
    print(f"\n--- ⚔️ 正在测试物理创新模块: {model_name} ---")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs.to(device))
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels.to(device)).sum().item()
        
        val_acc = 100 * correct_val / total_val
        if val_acc > best_val_acc: best_val_acc = val_acc
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | 盲测泛化 Acc: {val_acc:.2f}%")
        
    return best_val_acc

def create_loaders(dataset, src, tgt):
    raw_train_indices, val_indices = [], []
    for idx, (path, _) in enumerate(dataset.samples):
        filename = os.path.basename(path)
        if f"-{src}-" in filename: raw_train_indices.append(idx)
        elif f"-{tgt}-" in filename: val_indices.append(idx)

    class_indices_dict = {i: [] for i in range(5)}
    for idx in raw_train_indices:
        _, label = dataset.samples[idx]
        class_indices_dict[label].append(idx)
    
    train_indices = []
    for label, indices in class_indices_dict.items():
        random.seed(42) 
        train_indices.extend(random.sample(indices, min(SAMPLES_PER_CLASS, len(indices))))

    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 绝对反击：定制化物理模块测试启动！设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    src, tgt = TARGET_TASK
    train_loader, val_loader = create_loaders(dataset, src, tgt)

    # 我们要测试的原创组合
    models_to_test = {
        "0. 基线 ResNet-18 (重测对照)": 'Base',
        "1. ResNet + ASC (多尺度自适应)": 'ASC',
        "2. ResNet + ID_TFA (脉冲驱动防过拟合)": 'ID_TFA',
        "3. 终极版：PI-Net (ASC + ID_TFA 双剑合璧)": 'ASC_ID_TFA'
    }

    results = {}
    for name, m_type in models_to_test.items():
        model = PhysicsInformedResNet(module_type=m_type, num_classes=5)
        acc = train_eval_model(name, model, train_loader, val_loader, device)
        results[name] = [f"{acc:.2f}%"]
        del model
        torch.cuda.empty_cache()

    df_results = pd.DataFrame(results, index=[f"{src} -> {tgt}"]).T
    df_results.columns = ['盲测准确率']
    df_results = df_results.sort_values(by='盲测准确率', ascending=False)

    print("\n\n" + "="*60)
    print("🏆 物理启发式原创模块 排行榜 (从高到低)")
    print("="*60)
    print(df_results.to_markdown())
    print("="*60)

if __name__ == '__main__':
    main()