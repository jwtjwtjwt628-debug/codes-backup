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
SAMPLES_PER_CLASS = 50          # 极其苛刻的小样本
TARGET_TASK = ('A', 'D')        # 专攻痛点
# ============================================

# =====================================================================
# 🌟 第一部分：六大顶级特征增强模块库
# =====================================================================

# 1. 坐标注意力 (CoordAtt) - 最适合 CWT 时频图追踪
class h_swish(nn.Module):
    def forward(self, x): return x * F.relu6(x + 3) / 6
class CoordAtt(nn.Module):
    def __init__(self, inp, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_h * a_w

# 2. 无参注意力 (SimAM) - 防过拟合神器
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

# 3. 结构化丢弃 (DropBlock) - 强制全局域泛化
class DropBlock2D(nn.Module):
    def __init__(self, drop_prob=0.2, block_size=3):
        super(DropBlock2D, self).__init__()
        self.drop_prob = drop_prob
        self.block_size = block_size
    def forward(self, x):
        if not self.training or self.drop_prob == 0.: return x
        gamma = self.drop_prob / (self.block_size ** 2) * (x.shape[-1] ** 2) / ((x.shape[-1] - self.block_size + 1) ** 2)
        mask = (torch.rand(x.shape[0], *x.shape[2:]) < gamma).float().to(x.device)
        mask = F.max_pool2d(mask.unsqueeze(1), kernel_size=self.block_size, stride=1, padding=self.block_size // 2)
        mask = 1 - mask
        return x * mask * (mask.numel() / mask.sum())

# 4. 多尺度空洞池化 (ASPP) - 应对转速宽窄畸变
class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels=512):
        super(ASPP, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels//4, 1, bias=False)
        self.conv2 = nn.Conv2d(in_channels, out_channels//4, 3, padding=2, dilation=2, bias=False)
        self.conv3 = nn.Conv2d(in_channels, out_channels//4, 3, padding=4, dilation=4, bias=False)
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Conv2d(in_channels, out_channels//4, 1, bias=False))
        self.out_conv = nn.Conv2d(out_channels, out_channels, 1, bias=False)
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = F.interpolate(self.global_avg_pool(x), size=x.shape[2:], mode='bilinear', align_corners=False)
        out = torch.cat([x1, x2, x3, x4], dim=1)
        return self.out_conv(out)

# 5 & 6. ECA & CBAM (之前的，精简版)
class ECABlock(nn.Module):
    def __init__(self, channel, k_size=3):
        super(ECABlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
    def forward(self, x):
        y = self.conv(self.avg_pool(x).squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return x * torch.sigmoid(y).expand_as(x)

class CBAMBlock(nn.Module):
    def __init__(self, in_planes):
        super(CBAMBlock, self).__init__()
        self.ca_fc = nn.Sequential(nn.Conv2d(in_planes, in_planes//16, 1, bias=False), nn.ReLU(), nn.Conv2d(in_planes//16, in_planes, 1, bias=False))
        self.sa_conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
    def forward(self, x):
        ca = torch.sigmoid(self.ca_fc(nn.AdaptiveAvgPool2d(1)(x)) + self.ca_fc(nn.AdaptiveMaxPool2d(1)(x)))
        x = x * ca
        sa = torch.sigmoid(self.sa_conv(torch.cat([torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]], dim=1)))
        return x * sa

# =====================================================================
# 🌟 第二部分：海选主网络构建器
# =====================================================================
class DynamicResNet(nn.Module):
    def __init__(self, module_name='None', num_classes=5):
        super(DynamicResNet, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(resnet.children())[:-2]) # 截取到 layer4 (输出 512, 7x7)
        
        # 动态接入海选模块
        self.module_name = module_name
        if module_name == 'CoordAtt': self.enhance = CoordAtt(inp=512)
        elif module_name == 'SimAM': self.enhance = SimAM()
        elif module_name == 'ASPP': self.enhance = ASPP(in_channels=512, out_channels=512)
        elif module_name == 'DropBlock': self.enhance = DropBlock2D(drop_prob=0.3, block_size=3)
        elif module_name == 'ECA': self.enhance = ECABlock(channel=512)
        elif module_name == 'CBAM': self.enhance = CBAMBlock(in_planes=512)
        else: self.enhance = nn.Identity()
            
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.enhance(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# =====================================================================
# 🌟 第三部分：集成训练引擎
# =====================================================================
def train_eval_model(model_name, model, train_loader, val_loader, device):
    print(f"\n--- ⚔️ 正在测试模块: {model_name} ---")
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
    print(f"🔥 神农尝百草：深度特征模块海选实验启动！设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    src, tgt = TARGET_TASK
    train_loader, val_loader = create_loaders(dataset, src, tgt)

    models_to_test = {
        "0. 基线 ResNet-18": 'None',
        "1. + ECA (高效通道)": 'ECA',
        "2. + CBAM (双重注意)": 'CBAM',
        "3. + CoordAtt (坐标/时频注意)": 'CoordAtt',
        "4. + SimAM (无参能量注意)": 'SimAM',
        "5. + DropBlock (结构化抗过拟合)": 'DropBlock',
        "6. + ASPP (多尺度空洞特征)": 'ASPP'
    }

    results = {}
    for name, m_type in models_to_test.items():
        model = DynamicResNet(module_name=m_type, num_classes=5)
        acc = train_eval_model(name, model, train_loader, val_loader, device)
        results[name] = [f"{acc:.2f}%"]
        del model
        torch.cuda.empty_cache()

    df_results = pd.DataFrame(results, index=[f"{src} -> {tgt}"]).T
    df_results.columns = ['盲测准确率']
    df_results = df_results.sort_values(by='盲测准确率', ascending=False) # 自动按分数排名！

    print("\n\n" + "="*50)
    print("🏆 模块海选最终排行榜 (从高到低)")
    print("="*50)
    print(df_results.to_markdown())
    print("="*50)

if __name__ == '__main__':
    main()