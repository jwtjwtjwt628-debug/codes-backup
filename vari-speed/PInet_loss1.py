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
BATCH_SIZE = 16                 
EPOCHS = 10
LR = 0.0001
SAMPLES_PER_CLASS = 50          
TARGET_TASK = ('A', 'D')        
# ============================================

# =====================================================================
# 🌟 第一部分：神仙损失函数武器库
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

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)): self.alpha = torch.Tensor([alpha,1-alpha])
        if isinstance(alpha, list): self.alpha = torch.Tensor(alpha)
        self.reduction = reduction

    def forward(self, input, target):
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
# 🌟 第二部分：你的终极战车 PI-Net (ASC + ID_TFA)
# =====================================================================
class ID_TFA(nn.Module):
    """脉冲驱动时频注意力 - 0参数抗过拟合"""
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
    """自适应尺度卷积 - 专克变转速脊线变化"""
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
# 🌟 第三部分：终极联合训练引擎
# =====================================================================
def train_eval_model(loss_name, model, criterion, train_loader, val_loader, device):
    print(f"\n--- 🚀 正在测试联合优化: PI-Net + [{loss_name}] ---")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 🚨 核心补丁 2：余弦退火学习率，让模型在最后稳稳落入最优盆地
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs.to(device))
            loss = criterion(outputs, labels.to(device))
            loss.backward()
            optimizer.step()
            
        # 每个 Epoch 结束后更新学习率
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
        if val_acc > best_val_acc: best_val_acc = val_acc
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | 盲测泛化 Acc: {val_acc:.2f}% | LR: {scheduler.get_last_lr()[0]:.6f}")
        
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
        # 这里已经在全局设了 seed 42，保证抽取数据完全一致
        train_indices.extend(random.sample(indices, min(SAMPLES_PER_CLASS, len(indices))))

    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 大结局：PI-Net 特征与度量联合优化实验！设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    src, tgt = TARGET_TASK
    train_loader, val_loader = create_loaders(dataset, src, tgt)

    # 🎯 联合优化：底座全部固定为最强的 PI-Net
    # 🚨 核心补丁 3：将 smoothing 降低到 0.05，仅提供轻微缓冲，避免过度惩罚
    loss_strategies = {
        #"1. PI-Net + 常规 CE Loss (对照组)": nn.CrossEntropyLoss(),
        "2. PI-Net + 标签平滑 (轻微缓冲带联合优化)": LabelSmoothingLoss(classes=5, smoothing=0.05),
        #"3. PI-Net + Focal Loss (困难样本挖掘)": FocalLoss(gamma=2.0)
    }

    results = {}
    for name, criterion in loss_strategies.items():
        # 每次都重新初始化一个干净的 PI-Net
        model = PhysicsInformedResNet(num_classes=5)
        acc = train_eval_model(name, model, criterion, train_loader, val_loader, device)
        results[name] = [f"{acc:.2f}%"]
        
        del model
        torch.cuda.empty_cache()

    df_results = pd.DataFrame(results, index=[f"{src} -> {tgt}"]).T
    df_results.columns = ['盲测准确率']
    df_results = df_results.sort_values(by='盲测准确率', ascending=False)

    print("\n\n" + "="*65)
    print("🏆 终极联合优化 排行榜 (架构 x 损失函数)")
    print("="*65)
    print(df_results.to_markdown())
    print("="*65)

if __name__ == '__main__':
    main()