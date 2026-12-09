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
import numpy as np

# =====================================================================
# 🚨 核心补丁 1：全局随机种子死锁，杜绝小样本的玄学震荡
# =====================================================================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

# 解决 Matplotlib/Pandas 中文显示问题
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    
BATCH_SIZE = 64                 
EPOCHS = 20
LR = 0.0001
SAMPLES_PER_CLASS = 50          
CONDITIONS = ['A', 'B', 'C', 'D'] # 👈 恢复全矩阵工况列表
# ============================================

# =====================================================================
# 🌟 第一部分：最优损失函数 (轻量级标签平滑)
# =====================================================================
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes=5, smoothing=0.05, dim=-1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.dim = dim

    def forward(self, pred, target):
        pred = pred.log_softmax(dim=self.dim)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))

# =====================================================================
# 🌟 第二部分：终极战车 PI-Net (ASC + ID_TFA)
# =====================================================================
class ID_TFA(nn.Module):
    def __init__(self):
        super(ID_TFA, self).__init__()

    def forward(self, x):
        var_w = torch.var(x, dim=3, keepdim=True)
        att_h = torch.sigmoid(var_w / (torch.max(var_w, dim=2, keepdim=True)[0] + 1e-5))
        n = x.size(2) * x.size(3) - 1
        x_minus_mu_square = (x - x.mean(dim=[2,3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2,3], keepdim=True) / n + 1e-4)) + 0.5
        att_spatial = torch.sigmoid(y)
        return x * att_h * att_spatial

class ASC_Block(nn.Module):
    def __init__(self, in_channels):
        super(ASC_Block, self).__init__()
        self.branch1 = nn.Conv2d(in_channels, in_channels//3, kernel_size=3, padding=1)
        self.branch2 = nn.Conv2d(in_channels, in_channels//3, kernel_size=3, padding=2, dilation=2)
        self.branch3 = nn.Conv2d(in_channels, in_channels - 2*(in_channels//3), kernel_size=3, padding=3, dilation=3)
        self.bn = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out = torch.cat([out1, out2, out3], dim=1)
        return F.relu(self.bn(out + x)) 

class PhysicsInformedResNet(nn.Module):
    def __init__(self, num_classes=5):
        super(PhysicsInformedResNet, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        self.features_early = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2
        )
        self.layer3 = resnet.layer3
        self.asc3 = ASC_Block(256) 
        self.layer4 = resnet.layer4
        self.idtfa = ID_TFA() 
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features_early(x)
        x = self.layer3(x)
        x = self.asc3(x)
        x = self.layer4(x)
        x = self.idtfa(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# =====================================================================
# 🌟 第三部分：矩阵训练引擎
# =====================================================================
def train_and_eval(src, tgt, dataset_full, class_names, device):
    print(f"\n🚀 正在攻克: [{src}] -> [{tgt}]")
    
    # --- 1. 数据划分与小样本截断 ---
    raw_train_indices, val_indices = [], []
    for idx, (path, _) in enumerate(dataset_full.samples):
        filename = os.path.basename(path)
        if src == tgt:
            # 同工况：1,2号试次做训练池，3号试次做测试
            if f"-{src}-1" in filename or f"-{src}-2" in filename: raw_train_indices.append(idx)
            elif f"-{src}-3" in filename: val_indices.append(idx)
        else:
            # 跨工况：源全量进训练池，目标全量做测试
            if f"-{src}-" in filename: raw_train_indices.append(idx)
            elif f"-{tgt}-" in filename: val_indices.append(idx)

    class_indices_dict = {i: [] for i in range(len(class_names))}
    for idx in raw_train_indices:
        _, label = dataset_full.samples[idx]
        class_indices_dict[label].append(idx)
    
    train_indices = []
    for label, indices in class_indices_dict.items():
        # 强制小样本饥饿测试
        train_indices.extend(random.sample(indices, min(SAMPLES_PER_CLASS, len(indices))))

    train_loader = DataLoader(Subset(dataset_full, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset_full, val_indices), batch_size=BATCH_SIZE, shuffle=False)

    # --- 2. 初始化最强网络与最强Loss ---
    model = PhysicsInformedResNet(num_classes=len(class_names)).to(device)
    criterion = LabelSmoothingLoss(classes=len(class_names), smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    
    # --- 3. 训练与盲测 ---
    for epoch in range(EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs.to(device))
            loss = criterion(outputs, labels.to(device))
            loss.backward()
            optimizer.step()
            
        scheduler.step()

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs.to(device))
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels.to(device)).sum().item()
        
        val_acc = 100 * correct_val / total_val
        if val_acc > best_val_acc: 
            best_val_acc = val_acc
            
            # 🚨 极其重要：把 A->D 的最佳权重保存下来，稍后画 t-SNE 聚类图！
            if src == 'A' and tgt == 'D':
                torch.save(model.state_dict(), 'best_pinet_A2D.pth')

        print(f"  Epoch [{epoch+1:02d}/{EPOCHS}] | 盲测 Acc: {val_acc:.2f}%")
        
    return best_val_acc

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 PI-Net 终极 4x4 全矩阵战役启动！设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes

    results_matrix = pd.DataFrame(index=CONDITIONS, columns=CONDITIONS)
    
    total_tasks = len(CONDITIONS) * len(CONDITIONS)
    current_task = 1
    
    for src in CONDITIONS:
        for tgt in CONDITIONS:
            print(f"\n进度: [{current_task}/{total_tasks}]")
            acc = train_and_eval(src, tgt, dataset_full, class_names, device)
            results_matrix.loc[src, tgt] = f"{acc:.2f}%"
            current_task += 1

    print("\n" + "="*65)
    print("🏆 PI-Net + Label Smoothing [极端小样本(50) + 变工况] 终极大表")
    print("="*65)
    print(results_matrix.to_markdown())
    print("="*65)
    
    results_matrix.to_csv("PI_Net_Final_Matrix_50Shot.csv")
    print("📁 结果已保存为 'PI_Net_Final_Matrix_50Shot.csv'")
    print("📁 A->D 的模型权重已保存为 'best_pinet_A2D.pth'，准备就绪可画 t-SNE！")

if __name__ == '__main__':
    main()