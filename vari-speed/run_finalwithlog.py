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
import logging # 🚨 新增：日志模块

# =====================================================================
# 🚨 核心补丁 0：工业级日志系统 (双路输出：终端 + 本地文件)
# =====================================================================
def setup_logger(log_file='train_matrix.log'):
    logger = logging.getLogger('PINet_Training')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        # 文件处理器：实时写硬盘
        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        # 终端处理器：输出到 VS Code
        ch = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(message)s', "%Y-%m-%d %H:%M:%S")
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger

logger = setup_logger()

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
CONDITIONS = ['A', 'B', 'C', 'D'] 
CKPT_PATH = 'latest_checkpoint.pth' # 🚨 新增：断点文件路径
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
# (保持不变)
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
# 🌟 第三部分：矩阵训练引擎 (带断点续训)
# =====================================================================
def train_and_eval(src, tgt, dataset_full, class_names, device, ckpt_data=None, current_matrix=None):
    logger.info(f"\n🚀 正在攻克: [{src}] -> [{tgt}]")
    
    # --- 1. 数据划分与小样本截断 ---
    raw_train_indices, val_indices = [], []
    for idx, (path, _) in enumerate(dataset_full.samples):
        filename = os.path.basename(path)
        if src == tgt:
            if f"-{src}-1" in filename or f"-{src}-2" in filename: raw_train_indices.append(idx)
            elif f"-{src}-3" in filename: val_indices.append(idx)
        else:
            if f"-{src}-" in filename: raw_train_indices.append(idx)
            elif f"-{tgt}-" in filename: val_indices.append(idx)

    class_indices_dict = {i: [] for i in range(len(class_names))}
    for idx in raw_train_indices:
        _, label = dataset_full.samples[idx]
        class_indices_dict[label].append(idx)
    
    train_indices = []
    for label, indices in class_indices_dict.items():
        train_indices.extend(random.sample(indices, min(SAMPLES_PER_CLASS, len(indices))))

    train_loader = DataLoader(Subset(dataset_full, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset_full, val_indices), batch_size=BATCH_SIZE, shuffle=False)

    # --- 2. 初始化网络 ---
    model = PhysicsInformedResNet(num_classes=len(class_names)).to(device)
    criterion = LabelSmoothingLoss(classes=len(class_names), smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    start_epoch = 0
    best_val_acc = 0.0

    # 🚨 新增：加载断点状态
    if ckpt_data is not None:
        model.load_state_dict(ckpt_data['model'])
        optimizer.load_state_dict(ckpt_data['optimizer'])
        scheduler.load_state_dict(ckpt_data['scheduler'])
        start_epoch = ckpt_data['epoch'] + 1
        best_val_acc = ckpt_data['best_val_acc']
        
        # 恢复随机数状态，确保断点后的抽取一致
        random.setstate(ckpt_data['random_state'])
        np.random.set_state(ckpt_data['np_random_state'])
        torch.set_rng_state(ckpt_data['torch_rng_state'])
        
        logger.info(f"⚡ 成功恢复进度！从 Epoch {start_epoch + 1} 继续跑，当前最佳 Acc: {best_val_acc:.2f}%")
        
        if start_epoch >= EPOCHS:
            logger.info(f"✅ 任务 [{src}] -> [{tgt}] 在中断前已跑完，直接返回结果。")
            return best_val_acc

    # --- 3. 训练与盲测 ---
    for epoch in range(start_epoch, EPOCHS):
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
            if src == 'A' and tgt == 'D':
                torch.save(model.state_dict(), 'best_pinet_A2D.pth')

        logger.info(f"  Epoch [{epoch+1:02d}/{EPOCHS}] | 盲测 Acc: {val_acc:.2f}%")
        
        # 🚨 新增：每个 Epoch 跑完立即实时落地断点！断电也不怕！
        checkpoint = {
            'src': src,
            'tgt': tgt,
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_val_acc': best_val_acc,
            'results_matrix': current_matrix, 
            'random_state': random.getstate(),
            'np_random_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state()
        }
        torch.save(checkpoint, CKPT_PATH)
        
    return best_val_acc

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🔥 PI-Net 终极 4x4 全矩阵战役启动！设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes

    results_matrix = pd.DataFrame(index=CONDITIONS, columns=CONDITIONS)
    
    # 🚨 新增：检测是否有残存的断点文件，定位到中断的具体任务位置
    ckpt_data = None
    start_src_idx, start_tgt_idx = 0, 0
    
    if os.path.exists(CKPT_PATH):
        logger.info(f"🚨 检测到异常中断存档 '{CKPT_PATH}'，正在加载...")
        ckpt_data = torch.load(CKPT_PATH, weights_only=False)
        #ckpt_data = torch.load(CKPT_PATH)
        start_src = ckpt_data['src']
        start_tgt = ckpt_data['tgt']
        start_src_idx = CONDITIONS.index(start_src)
        start_tgt_idx = CONDITIONS.index(start_tgt)
        
        # 如果中断前已经有了部分大表数据，一并恢复过来
        if ckpt_data['results_matrix'] is not None:
            results_matrix = ckpt_data['results_matrix']
            
        logger.info(f"📌 锁定中断位置: 源域 {start_src} -> 目标域 {start_tgt}")

    total_tasks = len(CONDITIONS) * len(CONDITIONS)
    
    # 🚨 修改：外层循环支持从断点位置跳跃启动
    for i in range(start_src_idx, len(CONDITIONS)):
        src = CONDITIONS[i]
        curr_tgt_start = start_tgt_idx if i == start_src_idx else 0
        
        for j in range(curr_tgt_start, len(CONDITIONS)):
            tgt = CONDITIONS[j]
            current_task_num = i * len(CONDITIONS) + j + 1
            logger.info(f"\n整体进度: [{current_task_num}/{total_tasks}]")
            
            # 只有刚好落在断点对应的那个 task 上时，才传入 ckpt_data
            is_resume_task = (ckpt_data is not None) and (i == start_src_idx) and (j == start_tgt_idx)
            
            acc = train_and_eval(src, tgt, dataset_full, class_names, device, 
                                 ckpt_data if is_resume_task else None, 
                                 results_matrix)
            
            results_matrix.loc[src, tgt] = f"{acc:.2f}%"
            # 跑完一个小任务，立刻存一个最终矩阵 csv
            results_matrix.to_csv("PI_Net_Final_Matrix_50Shot.csv")
            
            # 断点消费完毕，清空，接下来的新任务重新从头跑
            if is_resume_task:
                ckpt_data = None

    logger.info("\n" + "="*65)
    logger.info("🏆 PI-Net + Label Smoothing [极端小样本(50) + 变工况] 终极大表")
    logger.info("="*65)
    logger.info("\n" + results_matrix.to_markdown())
    logger.info("="*65)
    
    logger.info("📁 结果已保存为 'PI_Net_Final_Matrix_50Shot.csv'")
    logger.info("📁 A->D 的模型权重已保存为 'best_pinet_A2D.pth'，准备就绪可画 t-SNE！")
    
    # 彻底跑完大表后，可以删掉断点文件，为下一次干干净净的实验腾出空间
    if os.path.exists(CKPT_PATH):
        os.remove(CKPT_PATH)
        logger.info("🧹 训练圆满结束，已自动清理临时断点文件。")

if __name__ == '__main__':
    main()