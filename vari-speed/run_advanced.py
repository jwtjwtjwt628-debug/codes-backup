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
# 🌟 高级域泛化与增强模块库
# =====================================================================

# 1. IBN 模块 (一半 IN 消除工况风格，一半 BN 保留故障内容)
class IBNLayer(nn.Module):
    def __init__(self, channels):
        super(IBNLayer, self).__init__()
        self.half = channels // 2
        self.IN = nn.InstanceNorm2d(self.half, affine=True)
        self.BN = nn.BatchNorm2d(channels - self.half)
    def forward(self, x):
        split = torch.split(x, [self.half, x.shape[1] - self.half], dim=1)
        out1 = self.IN(split[0].contiguous())
        out2 = self.BN(split[1].contiguous())
        return torch.cat((out1, out2), dim=1)

# 2. 无参注意力 SimAM (保留上次的最强者)
class SimAM(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()
        self.e_lambda = e_lambda
    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2,3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2,3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * torch.sigmoid(y)

# 3. SpecAugment 时频掩膜 (直接作用于张量的增强操作)
def apply_spec_augment(x, freq_mask_ratio=0.15, time_mask_ratio=0.15):
    """
    随机抹去一定比例的频率带(横条)和时间带(竖条)
    """
    b, c, h, w = x.shape
    cloned_x = x.clone()
    for i in range(b):
        # Frequency masking (横条)
        f_mask_size = int(h * freq_mask_ratio)
        f0 = random.randint(0, h - f_mask_size)
        cloned_x[i, :, f0:f0 + f_mask_size, :] = 0
        
        # Time masking (竖条)
        t_mask_size = int(w * time_mask_ratio)
        t0 = random.randint(0, w - t_mask_size)
        cloned_x[i, :, :, t0:t0 + t_mask_size] = 0
    return cloned_x

# =====================================================================
# 🌟 主网络构建器
# =====================================================================
class AdvancedResNet(nn.Module):
    def __init__(self, strategy='None', num_classes=5):
        super(AdvancedResNet, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.strategy = strategy
        
        # 基础层
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        # Layer 1 ~ 4
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # 动态接入域泛化模块 (IBN)
        self.ibn1 = IBNLayer(64) if strategy == 'IBN' else nn.Identity()
        self.ibn2 = IBNLayer(128) if strategy == 'IBN' else nn.Identity()
        self.ibn3 = IBNLayer(256) if strategy == 'IBN' else nn.Identity()
        
        # 动态接入注意力模块 (SimAM)
        self.simam = SimAM() if 'SimAM' in strategy else nn.Identity()

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x, apply_aug=False):
        # 在训练期间，如果策略包含 SpecAugment，则实施时频掩膜
        if apply_aug and self.training and 'SpecAugment' in self.strategy:
            x = apply_spec_augment(x)

        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        
        x = self.layer1(x)
        x = self.ibn1(x)
        
        x = self.layer2(x)
        x = self.ibn2(x)
        
        x = self.layer3(x)
        x = self.ibn3(x)
        
        x = self.layer4(x)
        x = self.simam(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# =====================================================================
# 🌟 集成训练引擎
# =====================================================================
def train_eval_model(model_name, model, train_loader, val_loader, device):
    print(f"\n--- ⚔️ 正在测试高级策略: {model_name} ---")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            # 传入 apply_aug=True 激活可能存在的掩膜增强
            loss = criterion(model(inputs.to(device), apply_aug=True), labels.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs.to(device), apply_aug=False) # 测试时绝不能掩膜！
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
    print(f"🔥 深水区破局：高级域泛化与增强策略海选！设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    src, tgt = TARGET_TASK
    train_loader, val_loader = create_loaders(dataset, src, tgt)

    strategies_to_test = {
        "0. 基线 ResNet-18 (重测对照)": 'None',
        "1. IBN-Net (特征域泛化对齐)": 'IBN',
        "2. ResNet + SpecAugment (时频掩膜增强)": 'SpecAugment',
        "3. ResNet + SimAM + SpecAugment (终极防过拟合)": 'SimAM_SpecAugment'
    }

    results = {}
    for name, strategy in strategies_to_test.items():
        model = AdvancedResNet(strategy=strategy, num_classes=5)
        acc = train_eval_model(name, model, train_loader, val_loader, device)
        results[name] = [f"{acc:.2f}%"]
        del model
        torch.cuda.empty_cache()

    df_results = pd.DataFrame(results, index=[f"{src} -> {tgt}"]).T
    df_results.columns = ['盲测准确率']
    df_results = df_results.sort_values(by='盲测准确率', ascending=False)

    print("\n\n" + "="*60)
    print("🏆 高级策略大逃杀最终排行榜 (从高到低)")
    print("="*60)
    print(df_results.to_markdown())
    print("="*60)

if __name__ == '__main__':
    main()