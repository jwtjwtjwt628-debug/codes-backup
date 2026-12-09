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
import logging

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    
BATCH_SIZE = 64                 
EPOCHS = 20
LR = 0.0001
SAMPLES_PER_CLASS = 50          
CONDITIONS = ['A', 'B', 'C', 'D'] 

# 🚨 核心切分：在此处一键切换你想跑的对比模型！
# 可选值: 'PINet' (你的主干), 'ResNet' (纯数据驱动基线), 'DANN' (经典域对抗迁移基准)
MODEL_TYPE = 'PINet'  

CKPT_PATH = f'{MODEL_TYPE}_latest_checkpoint.pth' 
CSV_NAME = f'{MODEL_TYPE}_Final_Matrix_50Shot.csv'
# ============================================

def setup_logger(log_file=f'{MODEL_TYPE}_train.log'):
    logger = logging.getLogger(f'{MODEL_TYPE}_Training')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        ch = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(message)s', "%Y-%m-%d %H:%M:%S")
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger

logger = setup_logger()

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

# =====================================================================
# 🌟 第一部分：损失函数与梯度反转层 (DANN专属)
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

class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

# =====================================================================
# 🌟 第二部分：模型库 (Baseline, DANN, PI-Net)
# =====================================================================

# 1. 纯数据驱动基准 ResNet-18
class BaselineResNet(nn.Module):
    def __init__(self, num_classes=5):
        super(BaselineResNet, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# 2. 领域对抗神经网络 DANN
class DANN_ResNet(nn.Module):
    def __init__(self, num_classes=5):
        super(DANN_ResNet, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        
        self.class_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(256, num_classes)
        )
        
        self.domain_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(256, 2)
        )

    def forward(self, x, alpha=None):
        features = self.feature_extractor(x)
        features = torch.flatten(features, 1)
        
        class_output = self.class_classifier(features)
        
        if alpha is not None:
            reverse_features = GradientReversalLayer.apply(features, alpha)
            domain_output = self.domain_classifier(reverse_features)
            return class_output, domain_output
        return class_output

# 3. 本文主干网络 PI-Net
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
        return self.fc(x)

def get_model(num_classes):
    if MODEL_TYPE == 'PINet':
        return PhysicsInformedResNet(num_classes)
    elif MODEL_TYPE == 'ResNet':
        return BaselineResNet(num_classes)
    elif MODEL_TYPE == 'DANN':
        return DANN_ResNet(num_classes)
    else:
        raise ValueError(f"未知的模型类型: {MODEL_TYPE}")

# =====================================================================
# 🌟 第三部分：矩阵训练引擎 
# =====================================================================
def train_and_eval(src, tgt, dataset_full, class_names, device, ckpt_data=None, current_matrix=None):
    logger.info(f"\n🚀 当前模型 [{MODEL_TYPE}] | 正在攻克: [{src}] -> [{tgt}]")
    
    # --- 1. 数据划分 ---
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

    train_loader = DataLoader(Subset(dataset_full, train_indices), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(Subset(dataset_full, val_indices), batch_size=BATCH_SIZE, shuffle=False)
    
    # 针对 DANN: 需要无标签的目标域数据参与对抗训练
    tgt_train_loader = None
    if MODEL_TYPE == 'DANN' and src != tgt:
        tgt_train_loader = DataLoader(Subset(dataset_full, val_indices), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    # --- 2. 初始化网络 ---
    model = get_model(len(class_names)).to(device)
    criterion_cls = LabelSmoothingLoss(classes=len(class_names), smoothing=0.05)
    criterion_domain = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    start_epoch = 0
    best_val_acc = 0.0

    if ckpt_data is not None:
        model.load_state_dict(ckpt_data['model'])
        optimizer.load_state_dict(ckpt_data['optimizer'])
        scheduler.load_state_dict(ckpt_data['scheduler'])
        start_epoch = ckpt_data['epoch'] + 1
        best_val_acc = ckpt_data['best_val_acc']
        random.setstate(ckpt_data['random_state'])
        np.random.set_state(ckpt_data['np_random_state'])
        torch.set_rng_state(ckpt_data['torch_rng_state'])
        
        logger.info(f"⚡ 成功恢复进度！从 Epoch {start_epoch + 1} 继续跑，当前最佳 Acc: {best_val_acc:.2f}%")
        if start_epoch >= EPOCHS:
            return best_val_acc

    # --- 3. 训练与盲测 ---
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        
        # DANN 训练逻辑
        if MODEL_TYPE == 'DANN' and src != tgt:
            len_dataloader = min(len(train_loader), len(tgt_train_loader))
            # 动态计算 GRL 的 alpha 参数 (随 epoch 逐渐增大对抗强度)
            p = float(epoch) / EPOCHS
            alpha = 2. / (1. + np.exp(-10 * p)) - 1
            
            src_iter = iter(train_loader)
            tgt_iter = iter(tgt_train_loader)
            
            for i in range(len_dataloader):
                src_data, src_labels = next(src_iter)
                tgt_data, _ = next(tgt_iter)
                
                src_data, src_labels = src_data.to(device), src_labels.to(device)
                tgt_data = tgt_data.to(device)
                
                optimizer.zero_grad()
                
                # 1. 源域前向传播
                domain_label_src = torch.zeros(src_data.size(0)).long().to(device)
                class_output, domain_output_src = model(src_data, alpha=alpha)
                err_s_label = criterion_cls(class_output, src_labels)
                err_s_domain = criterion_domain(domain_output_src, domain_label_src)
                
                # 2. 目标域前向传播
                domain_label_tgt = torch.ones(tgt_data.size(0)).long().to(device)
                _, domain_output_tgt = model(tgt_data, alpha=alpha)
                err_t_domain = criterion_domain(domain_output_tgt, domain_label_tgt)
                
                # 3. 联合优化损失
                loss = err_s_label + err_s_domain + err_t_domain
                loss.backward()
                optimizer.step()
                
        # 常规模型训练逻辑 (PI-Net 或 ResNet)
        else:
            for inputs, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(inputs.to(device))
                loss = criterion_cls(outputs, labels.to(device))
                loss.backward()
                optimizer.step()
            
        scheduler.step()

        # --- 评估阶段 ---
        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                # DANN 预测时不需要 domain_classifier，也不传入 alpha
                if MODEL_TYPE == 'DANN':
                    outputs = model(inputs.to(device), alpha=None)
                else:
                    outputs = model(inputs.to(device))
                    
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels.to(device)).sum().item()
        
        val_acc = 100 * correct_val / total_val
        if val_acc > best_val_acc: 
            best_val_acc = val_acc
            if src == 'A' and tgt == 'D':
                torch.save(model.state_dict(), f'best_{MODEL_TYPE}_A2D.pth')

        logger.info(f"  Epoch [{epoch+1:02d}/{EPOCHS}] | 盲测 Acc: {val_acc:.2f}%")
        
        checkpoint = {
            'src': src, 'tgt': tgt, 'epoch': epoch,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'best_val_acc': best_val_acc,
            'results_matrix': current_matrix, 
            'random_state': random.getstate(),
            'np_random_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state()
        }
        torch.save(checkpoint, CKPT_PATH)
        
    return best_val_acc

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🔥 [{MODEL_TYPE}] 终极 4x4 全矩阵战役启动！设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes

    results_matrix = pd.DataFrame(index=CONDITIONS, columns=CONDITIONS)
    
    ckpt_data = None
    start_src_idx, start_tgt_idx = 0, 0
    if os.path.exists(CKPT_PATH):
        logger.info(f"🚨 检测到异常中断存档 '{CKPT_PATH}'，正在加载...")
        ckpt_data = torch.load(CKPT_PATH, weights_only=False)
        start_src = ckpt_data['src']
        start_tgt = ckpt_data['tgt']
        start_src_idx = CONDITIONS.index(start_src)
        start_tgt_idx = CONDITIONS.index(start_tgt)
        if ckpt_data['results_matrix'] is not None:
            results_matrix = ckpt_data['results_matrix']
        logger.info(f"📌 锁定中断位置: 源域 {start_src} -> 目标域 {start_tgt}")

    total_tasks = len(CONDITIONS) * len(CONDITIONS)
    
    for i in range(start_src_idx, len(CONDITIONS)):
        src = CONDITIONS[i]
        curr_tgt_start = start_tgt_idx if i == start_src_idx else 0
        
        for j in range(curr_tgt_start, len(CONDITIONS)):
            tgt = CONDITIONS[j]
            current_task_num = i * len(CONDITIONS) + j + 1
            logger.info(f"\n整体进度: [{current_task_num}/{total_tasks}]")
            
            is_resume_task = (ckpt_data is not None) and (i == start_src_idx) and (j == start_tgt_idx)
            acc = train_and_eval(src, tgt, dataset_full, class_names, device, 
                                 ckpt_data if is_resume_task else None, results_matrix)
            
            results_matrix.loc[src, tgt] = f"{acc:.2f}%"
            results_matrix.to_csv(CSV_NAME)
            
            if is_resume_task: ckpt_data = None

    logger.info("\n" + "="*65)
    logger.info(f"🏆 {MODEL_TYPE} [极端小样本(50) + 变工况] 终极大表")
    logger.info("="*65)
    logger.info("\n" + results_matrix.to_markdown())
    logger.info("="*65)
    
    logger.info(f"📁 结果已保存为 '{CSV_NAME}'")
    logger.info(f"📁 A->D 的权重已保存为 'best_{MODEL_TYPE}_A2D.pth'")
    
    if os.path.exists(CKPT_PATH):
        os.remove(CKPT_PATH)
        logger.info("🧹 训练圆满结束，已自动清理临时断点文件。")

if __name__ == '__main__':
    main()