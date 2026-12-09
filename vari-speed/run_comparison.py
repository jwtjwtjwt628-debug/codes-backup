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
import time

DATA_DIR = './dataset_image'
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.0001
SAMPLES_PER_CLASS = 50
CONDITIONS = ['A', 'B', 'C', 'D']
DEVICE_ID = 1

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes=5, smoothing=0.05, dim=-1):
        super().__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.dim = dim

    def forward(self, pred, target):
        pred = pred.log_softmax(dim=self.dim)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))

# =====================================================================
# 1. DANN
# =====================================================================
class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class DANN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.class_classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(),
            nn.Linear(256, num_classes)
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(),
            nn.Linear(256, 2)
        )

    def forward(self, x, alpha=None):
        features = self.feature_extractor(x)
        features = torch.flatten(features, 1)
        class_output = self.class_classifier(features)
        if alpha is not None:
            reverse_features = GradientReversalFunction.apply(features, alpha)
            domain_output = self.domain_classifier(reverse_features)
            return class_output, domain_output
        return class_output

# =====================================================================
# 2. DAN (MMD)
# =====================================================================
class DAN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.bottleneck = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(0.5)
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        feat = self.feature_extractor(x)
        feat = torch.flatten(feat, 1)
        bn = self.bottleneck(feat)
        return self.fc(bn), bn

def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n = source.size(0) + target.size(0)
    total = torch.cat([source, target], dim=0)
    L2 = ((total.unsqueeze(0) - total.unsqueeze(1)) ** 2).sum(2)
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2) / (n ** 2 - n)
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bw_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2 / (bw + 1e-8)) for bw in bw_list]
    return sum(kernel_val) / len(kernel_val)

def mmd_loss(source, target):
    bs = source.size(0)
    kernels = guassian_kernel(source, target)
    XX = kernels[:bs, :bs]
    YY = kernels[bs:, bs:]
    XY = kernels[:bs, bs:]
    return torch.mean(XX) + torch.mean(YY) - 2 * torch.mean(XY)

# =====================================================================
# 3. Deep CORAL
# =====================================================================
class DeepCORAL(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.bottleneck = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(0.5)
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        feat = self.feature_extractor(x)
        feat = torch.flatten(feat, 1)
        bn = self.bottleneck(feat)
        return self.fc(bn), bn

def coral_loss(source, target):
    d = source.size(1)
    ns, nt = source.size(0), target.size(0)
    cs = (source.t() @ source - (source.sum(0).unsqueeze(1) @ source.sum(0).unsqueeze(0)) / ns) / (ns - 1)
    ct = (target.t() @ target - (target.sum(0).unsqueeze(1) @ target.sum(0).unsqueeze(0)) / nt) / (nt - 1)
    return torch.norm(cs - ct, p='fro') ** 2 / (4 * d * d)

# =====================================================================
# 数据加载
# =====================================================================
def create_loaders(dataset_full, src, tgt, class_names):
    raw_train_indices, val_indices = [], []
    for idx, (path, _) in enumerate(dataset_full.samples):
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

    class_indices_dict = {i: [] for i in range(len(class_names))}
    for idx in raw_train_indices:
        _, label = dataset_full.samples[idx]
        class_indices_dict[label].append(idx)

    train_indices = []
    for label, indices in class_indices_dict.items():
        train_indices.extend(random.sample(indices, min(SAMPLES_PER_CLASS, len(indices))))

    train_loader = DataLoader(Subset(dataset_full, train_indices),
                              batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(Subset(dataset_full, val_indices),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    return train_loader, val_loader, val_indices

# =====================================================================
# 训练引擎
# =====================================================================
def train_and_eval(model_type, src, tgt, dataset_full, class_names, device):
    seed_everything(42)
    num_classes = len(class_names)
    train_loader, val_loader, val_indices = create_loaders(dataset_full, src, tgt, class_names)

    if model_type == 'DANN':
        model = DANN(num_classes).to(device)
    elif model_type == 'DAN':
        model = DAN(num_classes).to(device)
    elif model_type == 'DeepCORAL':
        model = DeepCORAL(num_classes).to(device)

    criterion_cls = LabelSmoothingLoss(classes=num_classes, smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    tgt_train_loader = None
    if src != tgt:
        tgt_train_loader = DataLoader(Subset(dataset_full, val_indices),
                                      batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()

        if model_type == 'DANN' and src != tgt and tgt_train_loader is not None:
            len_dl = min(len(train_loader), len(tgt_train_loader))
            p = float(epoch) / EPOCHS
            alpha = 2. / (1. + np.exp(-10 * p)) - 1
            src_iter = iter(train_loader)
            tgt_iter = iter(tgt_train_loader)
            criterion_domain = nn.CrossEntropyLoss()

            for _ in range(len_dl):
                src_data, src_labels = next(src_iter)
                tgt_data, _ = next(tgt_iter)
                src_data, src_labels = src_data.to(device), src_labels.to(device)
                tgt_data = tgt_data.to(device)
                optimizer.zero_grad()

                class_out, domain_out_src = model(src_data, alpha=alpha)
                err_cls = criterion_cls(class_out, src_labels)
                err_d_src = criterion_domain(domain_out_src, torch.zeros(src_data.size(0)).long().to(device))
                _, domain_out_tgt = model(tgt_data, alpha=alpha)
                err_d_tgt = criterion_domain(domain_out_tgt, torch.ones(tgt_data.size(0)).long().to(device))

                (err_cls + err_d_src + err_d_tgt).backward()
                optimizer.step()

        elif model_type in ('DAN', 'DeepCORAL') and src != tgt and tgt_train_loader is not None:
            len_dl = min(len(train_loader), len(tgt_train_loader))
            src_iter = iter(train_loader)
            tgt_iter = iter(tgt_train_loader)
            transfer_weight = 0.5

            for _ in range(len_dl):
                src_data, src_labels = next(src_iter)
                tgt_data, _ = next(tgt_iter)
                src_data, src_labels = src_data.to(device), src_labels.to(device)
                tgt_data = tgt_data.to(device)
                optimizer.zero_grad()

                class_out_src, feat_src = model(src_data)
                _, feat_tgt = model(tgt_data)
                cls_loss = criterion_cls(class_out_src, src_labels)

                if model_type == 'DAN':
                    t_loss = mmd_loss(feat_src, feat_tgt)
                else:
                    t_loss = coral_loss(feat_src, feat_tgt)

                (cls_loss + transfer_weight * t_loss).backward()
                optimizer.step()

        else:
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                if model_type in ('DAN', 'DeepCORAL'):
                    outputs, _ = model(inputs)
                elif model_type == 'DANN':
                    outputs = model(inputs, alpha=None)
                else:
                    outputs = model(inputs)
                criterion_cls(outputs, labels).backward()
                optimizer.step()

        scheduler.step()

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if model_type == 'DANN':
                    outputs = model(inputs, alpha=None)
                elif model_type in ('DAN', 'DeepCORAL'):
                    outputs, _ = model(inputs)
                else:
                    outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        if total_val > 0:
            val_acc = 100 * correct_val / total_val
            if val_acc > best_val_acc:
                best_val_acc = val_acc

    return best_val_acc


def main():
    device = torch.device(f"cuda:{DEVICE_ID}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes
    print(f"Classes: {class_names} | Total: {len(dataset_full)}")

    model_types = ['DAN', 'DeepCORAL']

    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"  {model_type} - 4x4 Matrix")
        print(f"{'='*60}")
        t0 = time.time()
        results = pd.DataFrame(index=CONDITIONS, columns=CONDITIONS)

        for si, src in enumerate(CONDITIONS):
            for ti, tgt in enumerate(CONDITIONS):
                task_num = si * 4 + ti + 1
                acc = train_and_eval(model_type, src, tgt, dataset_full, class_names, device)
                results.loc[src, tgt] = f"{acc:.2f}%"
                print(f"  [{task_num:2d}/16] {src}->{tgt}: {acc:.2f}%")
                results.to_csv(f'{model_type}_Comparison_Matrix.csv')

        elapsed = time.time() - t0
        print(f"\n{model_type} done ({elapsed/60:.1f} min)")
        print(results.to_markdown())

    print("\nAll comparison experiments finished.")


if __name__ == '__main__':
    main()
