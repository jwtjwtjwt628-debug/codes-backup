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

# 解决 Matplotlib/Pandas 中文显示问题
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    
BATCH_SIZE = 16                 
EPOCHS = 10
LR = 0.0001
SAMPLES_PER_CLASS = 50          # 极其苛刻的小样本
TARGET_TASK = ('A', 'D')        # 专攻最难的跨域痛点
# ============================================

# =====================================================================
# 🌟 第一部分：神仙损失函数武器库
# =====================================================================

# 1. 标签平滑损失 (对抗 50 张小样本的过度自信)
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes=5, smoothing=0.15, dim=-1):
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

# 2. 焦点损失 (强迫网络盯住难以跨域的边缘/困难特征)
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)): self.alpha = torch.Tensor([alpha,1-alpha])
        if isinstance(alpha, list): self.alpha = torch.Tensor(alpha)
        self.reduction = reduction

    def forward(self, input, target):
        # input 是 ResNet 输出的未激活 logits
        ce_loss = F.cross_entropy(input, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            if self.alpha.type() != input.data.type():
                self.alpha = self.alpha.to(input.device)
            at = self.alpha.gather(0, target.data.view(-1))
            focal_loss = focal_loss * at
            
        if self.reduction == 'mean': return torch.mean(focal_loss)
        elif self.reduction == 'sum': return torch.sum(focal_loss)
        else: return focal_loss

# =====================================================================
# 🌟 第二部分：极简主网络 (去除所有花哨模块)
# =====================================================================
def get_base_resnet(num_classes=5):
    """最干净的官方 ResNet-18"""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

# =====================================================================
# 🌟 第三部分：集成训练引擎 (支持动态替换 Loss)
# =====================================================================
def train_eval_model(model_name, model, criterion, train_loader, val_loader, device):
    print(f"\n--- ⚔️ 正在测试 Loss 策略: {model_name} ---")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs.to(device))
            # 👈 这里调用传入的指定 Loss 函数
            loss = criterion(outputs, labels.to(device)) 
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
    print(f"🔥 特征度量空间破局：损失函数消融实验启动！设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    src, tgt = TARGET_TASK
    print(f"==============================================")
    print(f"🌟 挑战极限: 极少样本(50张) + 跨工况 [{src} -> {tgt}]")
    print(f"==============================================")
    
    train_loader, val_loader = create_loaders(dataset, src, tgt)

    # ==========================================
    # 🎯 定义要对比的 3 种 Loss 策略
    # ==========================================
    loss_strategies = {
        "1. Base CE Loss (常规交叉熵)": nn.CrossEntropyLoss(),
        "2. Label Smoothing Loss (标签平滑)": LabelSmoothingLoss(classes=5, smoothing=0.15),
        "3. Focal Loss (焦点困难样本挖掘)": FocalLoss(gamma=2.0)
    }

    results = {}
    for name, criterion in loss_strategies.items():
        # 每次都初始化一个全新的 Base ResNet18，保证公平对比
        model = get_base_resnet(num_classes=5)
        acc = train_eval_model(name, model, criterion, train_loader, val_loader, device)
        results[name] = [f"{acc:.2f}%"]
        
        # 释放显存
        del model
        torch.cuda.empty_cache()

    # 打印排行榜
    df_results = pd.DataFrame(results, index=[f"{src} -> {tgt}"]).T
    df_results.columns = ['盲测准确率']
    df_results = df_results.sort_values(by='盲测准确率', ascending=False)

    print("\n\n" + "="*60)
    print("🏆 损失函数度量空间大逃杀 最终排行榜")
    print("="*60)
    print(df_results.to_markdown())
    print("="*60)

if __name__ == '__main__':
    main()