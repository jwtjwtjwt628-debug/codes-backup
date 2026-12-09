"""
生成 t-SNE 特征可视化 + 训练收敛曲线
对每组任务同时跑 PI-Net 和 Baseline ResNet，方便对比
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import random
import pandas as pd

DATA_DIR = './dataset_image'
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.0001
SAMPLES_PER_CLASS = 50
DEVICE_ID = 2

TASKS = [('A', 'D'), ('B', 'D'), ('C', 'D'), ('A', 'B'), ('A', 'C')]

OUTPUT_DIR = './figures'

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
# PI-Net
# =====================================================================
class ID_TFA(nn.Module):
    def __init__(self):
        super().__init__()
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
        super().__init__()
        self.branch1 = nn.Conv2d(in_channels, in_channels//3, kernel_size=3, padding=1)
        self.branch2 = nn.Conv2d(in_channels, in_channels//3, kernel_size=3, padding=2, dilation=2)
        self.branch3 = nn.Conv2d(in_channels, in_channels - 2*(in_channels//3), kernel_size=3, padding=3, dilation=3)
        self.bn = nn.BatchNorm2d(in_channels)
    def forward(self, x):
        out = torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1)
        return F.relu(self.bn(out + x))

class PhysicsInformedResNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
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

# =====================================================================
# Baseline ResNet-18
# =====================================================================
class BaselineResNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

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
    return train_loader, val_loader

# =====================================================================
# 训练 + 记录曲线
# =====================================================================
def train_with_curves(model, train_loader, val_loader, device, num_classes):
    criterion = LabelSmoothingLoss(classes=num_classes, smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        scheduler.step()
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_acc = 100 * correct_val / total_val
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f"    Epoch [{epoch+1:02d}/{EPOCHS}] loss={train_loss:.4f} train={train_acc:.1f}% val={val_acc:.1f}%")

    model.load_state_dict(best_state)
    return model, history, best_val_acc

# =====================================================================
# 特征提取
# =====================================================================
def extract_features(model, dataloader, device):
    model.eval()
    features, labels_list = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            if isinstance(model, PhysicsInformedResNet):
                x = model.features_early(inputs)
                x = model.layer3(x)
                x = model.asc3(x)
                x = model.layer4(x)
                x = model.idtfa(x)
                x = model.avgpool(x)
                x = torch.flatten(x, 1)
            elif isinstance(model, BaselineResNet):
                x = model.features(inputs)
                x = torch.flatten(x, 1)
            features.append(x.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.concatenate(features), np.concatenate(labels_list)

# =====================================================================
# 绘图
# =====================================================================
def subsample_features(feat, lbl, max_per_class=150):
    """每类最多保留 max_per_class 个样本，降低 t-SNE 密度"""
    rng = np.random.RandomState(42)
    indices = []
    for c in np.unique(lbl):
        idx_c = np.where(lbl == c)[0]
        if len(idx_c) > max_per_class:
            idx_c = rng.choice(idx_c, max_per_class, replace=False)
        indices.extend(idx_c)
    indices = sorted(indices)
    return feat[indices], lbl[indices]


def plot_tsne_pair(feat_base, lbl_base, feat_pinet, lbl_pinet, class_names, src, tgt, acc_base, acc_pinet):
    """并排画 baseline vs PI-Net 的 t-SNE"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    palette = sns.color_palette("Set1", len(class_names))

    for ax, feat, lbl, title, acc in [
        (axes[0], feat_base, lbl_base, 'ResNet-18', acc_base),
        (axes[1], feat_pinet, lbl_pinet, 'PI-Net (Ours)', acc_pinet)
    ]:
        feat_sub, lbl_sub = subsample_features(feat, lbl, max_per_class=150)
        tsne = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
        coords = tsne.fit_transform(feat_sub)
        for i, cls in enumerate(class_names):
            mask = lbl_sub == i
            ax.scatter(coords[mask, 0], coords[mask, 1],
                      c=[palette[i]], label=cls, s=8, alpha=0.7,
                      edgecolors='white', linewidths=0.3)
        ax.set_title(f'{title}  (Acc: {acc:.2f}%)', fontsize=14, fontweight='bold')
        ax.set_xlabel('t-SNE Dim 1', fontsize=12)
        ax.set_ylabel('t-SNE Dim 2', fontsize=12)
        ax.legend(title='Fault Type', fontsize=9, title_fontsize=10, loc='best', frameon=True)

    fig.suptitle(f'Feature Visualization: {src} → {tgt}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f'tsne_{src}_to_{tgt}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => {path}")

    # 也单独保存 PI-Net 的
    fig2, ax2 = plt.subplots(figsize=(8, 6.5))
    feat_sub2, lbl_sub2 = subsample_features(feat_pinet, lbl_pinet, max_per_class=150)
    tsne2 = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
    coords2 = tsne2.fit_transform(feat_sub2)
    for i, cls in enumerate(class_names):
        mask = lbl_sub2 == i
        ax2.scatter(coords2[mask, 0], coords2[mask, 1],
                   c=[palette[i]], label=cls, s=10, alpha=0.7,
                   edgecolors='white', linewidths=0.3)
    ax2.set_title(f'PI-Net Feature Visualization ({src} → {tgt}, Acc: {acc_pinet:.2f}%)',
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('t-SNE Dim 1', fontsize=12)
    ax2.set_ylabel('t-SNE Dim 2', fontsize=12)
    ax2.legend(title='Fault Type', fontsize=10, title_fontsize=11, loc='best', frameon=True)
    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, f'tsne_{src}_to_{tgt}_pinet_only.png')
    fig2.savefig(path2, dpi=300, bbox_inches='tight')
    plt.close(fig2)
    print(f"  => {path2}")


def plot_curves_pair(hist_base, hist_pinet, src, tgt, acc_base, acc_pinet):
    """并排画 loss 和 val_acc 收敛曲线"""
    epochs_range = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(epochs_range, hist_base['train_loss'], 'b--o', markersize=4, label='ResNet-18')
    axes[0].plot(epochs_range, hist_pinet['train_loss'], 'r-s', markersize=4, label='PI-Net (Ours)')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Training Loss', fontsize=12)
    axes[0].set_title(f'Training Loss ({src} → {tgt})', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Val Acc
    axes[1].plot(epochs_range, hist_base['val_acc'], 'b--o', markersize=4, label=f'ResNet-18 ({acc_base:.1f}%)')
    axes[1].plot(epochs_range, hist_pinet['val_acc'], 'r-s', markersize=4, label=f'PI-Net ({acc_pinet:.1f}%)')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Test Accuracy (%)', fontsize=12)
    axes[1].set_title(f'Test Accuracy ({src} → {tgt})', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f'curves_{src}_to_{tgt}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => {path}")


def main():
    device = torch.device(f"cuda:{DEVICE_ID}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes
    num_classes = len(class_names)
    print(f"Classes: {class_names} | Total: {len(dataset_full)}\n")

    summary = []

    cache_dir = os.path.join(OUTPUT_DIR, 'feat_cache')
    os.makedirs(cache_dir, exist_ok=True)

    for src, tgt in TASKS:
        print(f"\n{'='*50}")
        print(f"  Task: {src} -> {tgt}")
        print(f"{'='*50}")

        cache_file = os.path.join(cache_dir, f'{src}_to_{tgt}.npz')

        if os.path.exists(cache_file):
            print(f"  Loading cached features from {cache_file}")
            data = np.load(cache_file, allow_pickle=True)
            feat_base, lbl_base = data['feat_base'], data['lbl_base']
            feat_pinet, lbl_pinet = data['feat_pinet'], data['lbl_pinet']
            acc_base, acc_pinet = float(data['acc_base']), float(data['acc_pinet'])
            hist_base, hist_pinet = data['hist_base'].item(), data['hist_pinet'].item()
        else:
            seed_everything(42)
            train_loader, val_loader = create_loaders(dataset_full, src, tgt, class_names)

            print(f"\n  [ResNet-18]")
            seed_everything(42)
            model_base = BaselineResNet(num_classes).to(device)
            model_base, hist_base, acc_base = train_with_curves(model_base, train_loader, val_loader, device, num_classes)

            print(f"\n  [PI-Net]")
            seed_everything(42)
            model_pinet = PhysicsInformedResNet(num_classes).to(device)
            model_pinet, hist_pinet, acc_pinet = train_with_curves(model_pinet, train_loader, val_loader, device, num_classes)

            print(f"\n  Extracting features...")
            feat_base, lbl_base = extract_features(model_base, val_loader, device)
            feat_pinet, lbl_pinet = extract_features(model_pinet, val_loader, device)

            np.savez(cache_file,
                     feat_base=feat_base, lbl_base=lbl_base,
                     feat_pinet=feat_pinet, lbl_pinet=lbl_pinet,
                     acc_base=acc_base, acc_pinet=acc_pinet,
                     hist_base=hist_base, hist_pinet=hist_pinet)
            print(f"  Cached features to {cache_file}")

            del model_base, model_pinet
            torch.cuda.empty_cache()

        summary.append({'task': f'{src}->{tgt}', 'ResNet': f'{acc_base:.2f}%', 'PINet': f'{acc_pinet:.2f}%'})

        # --- t-SNE ---
        print(f"  Plotting t-SNE...")
        plot_tsne_pair(feat_base, lbl_base, feat_pinet, lbl_pinet, class_names, src, tgt, acc_base, acc_pinet)

        # --- 收敛曲线 ---
        plot_curves_pair(hist_base, hist_pinet, src, tgt, acc_base, acc_pinet)

    print("\n\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    df = pd.DataFrame(summary)
    print(df.to_string(index=False))
    print(f"\nAll figures saved to {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()
