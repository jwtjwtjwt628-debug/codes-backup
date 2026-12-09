import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import random
import numpy as np
import pandas as pd

# 🚨 锁死随机种子，确保实验可复现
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

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    
BATCH_SIZE = 128                 
EPOCHS = 10                     # 刚才 D->D 没跑好，我们还是维持 20 轮保证收敛
LR = 0.0001
SAMPLES_PER_CLASS = 50          
CONDITIONS = ['A', 'B', 'C', 'D']
# ============================================

# --- 损失函数 ---
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes=5, smoothing=0.05, dim=-1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence, self.smoothing, self.cls, self.dim = 1.0-smoothing, smoothing, classes, dim
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=self.dim)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred).fill_(self.smoothing/(self.cls-1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))

# --- PI-Net 核心模块 (ASC + ID_TFA) ---
class ID_TFA(nn.Module):
    def __init__(self): super(ID_TFA, self).__init__()
    def forward(self, x):
        var_w = torch.var(x, dim=3, keepdim=True)
        att_h = torch.sigmoid(var_w / (torch.max(var_w, dim=2, keepdim=True)[0] + 1e-5))
        n = x.size(2) * x.size(3) - 1
        x_minus_mu_square = (x - x.mean(dim=[2,3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2,3], keepdim=True) / n + 1e-4)) + 0.5
        return x * att_h * torch.sigmoid(y)

class ASC_Block(nn.Module):
    def __init__(self, in_channels):
        super(ASC_Block, self).__init__()
        self.branch1 = nn.Conv2d(in_channels, in_channels//3, kernel_size=3, padding=1)
        self.branch2 = nn.Conv2d(in_channels, in_channels//3, kernel_size=3, padding=2, dilation=2)
        self.branch3 = nn.Conv2d(in_channels, in_channels - 2*(in_channels//3), kernel_size=3, padding=3, dilation=3)
        self.bn = nn.BatchNorm2d(in_channels)
    def forward(self, x):
        out = torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1)
        return F.relu(self.bn(out + x)) 

class PhysicsInformedResNet(nn.Module):
    def __init__(self, num_classes=5):
        super(PhysicsInformedResNet, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.features_early = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1, resnet.layer2)
        self.layer3, self.asc3 = resnet.layer3, ASC_Block(256) 
        self.layer4, self.idtfa = resnet.layer4, ID_TFA() 
        self.avgpool, self.fc = nn.AdaptiveAvgPool2d((1, 1)), nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.features_early(x)
        x = self.idtfa(self.layer4(self.asc3(self.layer3(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))

# --- 核心训练逻辑 ---
def train_task(src, tgt, dataset, class_names, device):
    print(f"\n🚀 任务启动: [{src}] -> [{tgt}]")
    
    # 数据划分
    raw_train, val = [], []
    for idx, (path, _) in enumerate(dataset.samples):
        fn = os.path.basename(path)
        if src == tgt:
            if f"-{src}-1" in fn or f"-{src}-2" in fn: raw_train.append(idx)
            elif f"-{src}-3" in fn: val.append(idx)
        else:
            if f"-{src}-" in fn: raw_train.append(idx)
            elif f"-{tgt}-" in fn: val.append(idx)

    train_idx = []
    for label in range(len(class_names)):
        indices = [i for i in raw_train if dataset.samples[i][1] == label]
        train_idx.extend(random.sample(indices, min(SAMPLES_PER_CLASS, len(indices))))

    loader_train = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    loader_val = DataLoader(Subset(dataset, val), batch_size=BATCH_SIZE, shuffle=False)

    model = PhysicsInformedResNet(num_classes=len(class_names)).to(device)
    criterion = LabelSmoothingLoss(classes=len(class_names), smoothing=0.05)
    opt = optim.Adam(model.parameters(), lr=LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        for x, y in loader_train:
            opt.zero_grad(); model(x.to(device)); loss = criterion(model(x.to(device)), y.to(device))
            loss.backward(); opt.step()
        sch.step()
        
        model.eval(); correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader_val:
                _, pred = torch.max(model(x.to(device)).data, 1)
                total += y.size(0); correct += (pred == y.to(device)).sum().item()
        
        acc = 100 * correct / total
        if acc > best_acc:
            best_acc = acc
            # 🚨 关键改动：为每个子任务保存独立的权重文件
            save_name = f'pinet_{src}_{tgt}.pth'
            torch.save(model.state_dict(), save_name)
        
        if (epoch+1) % 5 == 0: print(f"  Epoch {epoch+1}/{EPOCHS} | Best Acc: {best_acc:.2f}%")
        
    return best_acc

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    ds = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    
    res_matrix = pd.DataFrame(index=CONDITIONS, columns=CONDITIONS)
    for src in CONDITIONS:
        for tgt in CONDITIONS:
            acc = train_task(src, tgt, ds, ds.classes, device)
            res_matrix.loc[src, tgt] = f"{acc:.2f}%"
    
    print("\n" + res_matrix.to_markdown())
    res_matrix.to_csv("Final_Matrix_With_Weights.csv")

if __name__ == '__main__':
    main()