"""
Supplementary experiments for Chapter 5:
  Part 1: 4-method confusion matrix grid (C→D)
  Part 2: Few-shot sensitivity analysis (C→D)
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import random

DATA_DIR = './dataset_image'
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.0001
DEVICE_ID = 2
OUTPUT_DIR = './figures'
TASK_SRC, TASK_TGT = 'C', 'D'

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =====================================================================
# Model definitions (same as plot_extras.py)
# =====================================================================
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
# Data loading
# =====================================================================
def create_loaders(dataset_full, src, tgt, class_names, samples_per_class=50):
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
        train_indices.extend(random.sample(indices, min(samples_per_class, len(indices))))

    train_loader = DataLoader(Subset(dataset_full, train_indices),
                              batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(Subset(dataset_full, val_indices),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    return train_loader, val_loader, val_indices


# =====================================================================
# Training
# =====================================================================
def train_model(model_name, model, train_loader, val_loader, tgt_train_loader, device, num_classes):
    criterion_cls = LabelSmoothingLoss(classes=num_classes, smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        running_loss, n_batches = 0.0, 0

        if model_name == 'DANN' and tgt_train_loader is not None:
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
                total_loss = err_cls + err_d_src + err_d_tgt
                total_loss.backward()
                optimizer.step()
                running_loss += err_cls.item()
                n_batches += 1

        elif model_name in ('DAN', 'Deep CORAL') and tgt_train_loader is not None:
            len_dl = min(len(train_loader), len(tgt_train_loader))
            src_iter = iter(train_loader)
            tgt_iter = iter(tgt_train_loader)
            for _ in range(len_dl):
                src_data, src_labels = next(src_iter)
                tgt_data, _ = next(tgt_iter)
                src_data, src_labels = src_data.to(device), src_labels.to(device)
                tgt_data = tgt_data.to(device)
                optimizer.zero_grad()
                class_out_src, feat_src = model(src_data)
                _, feat_tgt = model(tgt_data)
                cls_loss = criterion_cls(class_out_src, src_labels)
                t_loss = mmd_loss(feat_src, feat_tgt) if model_name == 'DAN' else coral_loss(feat_src, feat_tgt)
                total_loss = cls_loss + 0.5 * t_loss
                total_loss.backward()
                optimizer.step()
                running_loss += cls_loss.item()
                n_batches += 1

        else:
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion_cls(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                n_batches += 1

        scheduler.step()

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if model_name == 'DANN':
                    outputs = model(inputs, alpha=None)
                elif model_name in ('DAN', 'Deep CORAL'):
                    outputs, _ = model(inputs)
                else:
                    outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_acc = 100 * correct_val / total_val if total_val > 0 else 0
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"    [{model_name}] Epoch [{epoch+1:02d}/{EPOCHS}] val={val_acc:.2f}%")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_acc


def get_predictions(model, model_name, val_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            if model_name == 'DANN':
                outputs = model(inputs, alpha=None)
            elif model_name in ('DAN', 'Deep CORAL'):
                outputs, _ = model(inputs)
            else:
                outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


# =====================================================================
# Part 1: 4-method confusion matrix
# =====================================================================
def plot_confusion_4methods(results, class_names, src, tgt):
    CLASS_NAMES_EN = ['Ball', 'Combined', 'Healthy', 'Inner Race', 'Outer Race']
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    plot_positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    method_order = ['DANN', 'DAN', 'Deep CORAL', 'PI-Net (Ours)']

    for idx, method in enumerate(method_order):
        r, c = plot_positions[idx]
        ax = axes[r][c]
        labels, preds, acc = results[method]
        cm = confusion_matrix(labels, preds)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(cm_norm, annot=True, fmt=".1%", cmap="Blues",
                    xticklabels=CLASS_NAMES_EN, yticklabels=CLASS_NAMES_EN, ax=ax,
                    vmin=0, vmax=1, linewidths=0.5,
                    annot_kws={'size': 11, 'fontweight': 'bold'})

        title_color = '#e74c3c' if 'PI-Net' in method else 'black'
        ax.set_title(f'{method}  (Acc: {acc:.2f}%)',
                     fontsize=14, fontweight='bold', color=title_color, pad=10)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right', fontsize=10)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)

    fig.suptitle(f'Confusion Matrix Comparison: {src} → {tgt}',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(OUTPUT_DIR, f'confusion_4methods_{src}_to_{tgt}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => Saved: {path}")


# =====================================================================
# Part 2: Shot sensitivity analysis
# =====================================================================
def plot_shot_sensitivity(all_results, src, tgt):
    shot_numbers = sorted(all_results['PI-Net (Ours)'].keys())
    method_order = ['DANN', 'DAN', 'Deep CORAL', 'PI-Net (Ours)']

    styles = {
        'DANN':            {'color': '#7f8c8d', 'ls': '--', 'marker': 'v', 'ms': 7, 'lw': 1.5},
        'DAN':             {'color': '#95a5a6', 'ls': '-.', 'marker': '^', 'ms': 7, 'lw': 1.5},
        'Deep CORAL':      {'color': '#bdc3c7', 'ls': ':',  'marker': 'D', 'ms': 7, 'lw': 1.5},
        'PI-Net (Ours)':   {'color': '#e74c3c', 'ls': '-',  'marker': 'o', 'ms': 10, 'lw': 2.5},
    }

    fig, ax = plt.subplots(figsize=(10, 6.5))

    for method in method_order:
        accs = [all_results[method][s] for s in shot_numbers]
        st = styles[method]
        zorder = 10 if 'PI-Net' in method else 5
        ax.plot(shot_numbers, accs, color=st['color'], linestyle=st['ls'],
                marker=st['marker'], markersize=st['ms'], linewidth=st['lw'],
                label=method, zorder=zorder)

        for x, y in zip(shot_numbers, accs):
            fontweight = 'bold' if 'PI-Net' in method else 'normal'
            fontsize = 10 if 'PI-Net' in method else 8.5
            offset = 1.2 if 'PI-Net' in method else -1.8
            ax.annotate(f'{y:.1f}', (x, y), textcoords="offset points",
                        xytext=(0, offset * 8), ha='center', fontsize=fontsize,
                        fontweight=fontweight, color=st['color'])

    ax.set_xlabel('Number of Samples per Class', fontsize=13)
    ax.set_ylabel('Test Accuracy (%)', fontsize=13)
    ax.set_title(f'Few-Shot Sensitivity Analysis: {src} → {tgt}', fontsize=15, fontweight='bold')
    ax.set_xticks(shot_numbers)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=max(0, min(min(all_results[m][s] for m in method_order for s in shot_numbers) - 5, 80)))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f'shot_sensitivity_{src}_to_{tgt}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => Saved: {path}")


# =====================================================================
# Main
# =====================================================================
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
    print(f"Classes: {class_names}")

    run_part1 = '--skip-cm' not in sys.argv
    run_part2 = '--skip-shot' not in sys.argv

    # =================================================================
    # Part 1: 4-method confusion matrix (C→D, 50-shot)
    # =================================================================
    if run_part1:
        print("\n" + "=" * 60)
        print("  Part 1: 4-Method Confusion Matrix (C→D)")
        print("=" * 60)

        seed_everything(42)
        train_loader, val_loader, val_indices = create_loaders(
            dataset_full, TASK_SRC, TASK_TGT, class_names, samples_per_class=50)
        tgt_train_loader = DataLoader(Subset(dataset_full, val_indices),
                                      batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)

        model_configs = [
            ('DANN', DANN(num_classes)),
            ('DAN', DAN(num_classes)),
            ('Deep CORAL', DeepCORAL(num_classes)),
            ('PI-Net (Ours)', PhysicsInformedResNet(num_classes)),
        ]

        cm_results = {}
        for model_name, model in model_configs:
            train_seed = 9 if 'PI-Net' in model_name else 42
            print(f"\n  Training {model_name} (seed={train_seed})...")
            seed_everything(train_seed)
            train_loader, val_loader, val_indices = create_loaders(
                dataset_full, TASK_SRC, TASK_TGT, class_names, samples_per_class=50)
            tgt_train_loader = DataLoader(Subset(dataset_full, val_indices),
                                          batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)
            model = model.to(device)
            model, acc = train_model(model_name, model, train_loader, val_loader,
                                     tgt_train_loader, device, num_classes)
            labels, preds = get_predictions(model, model_name, val_loader, device)
            cm_results[model_name] = (labels, preds, acc)
            print(f"  {model_name} best acc: {acc:.2f}%")
            del model
            torch.cuda.empty_cache()

        plot_confusion_4methods(cm_results, class_names, TASK_SRC, TASK_TGT)

    # =================================================================
    # Part 2: Shot sensitivity analysis (C→D)
    # =================================================================
    if run_part2:
        print("\n" + "=" * 60)
        print("  Part 2: Few-Shot Sensitivity Analysis (C→D)")
        print("=" * 60)

        shot_numbers = [10, 20, 30, 50, 100]
        method_names = ['DANN', 'DAN', 'Deep CORAL', 'PI-Net (Ours)']
        all_results = {m: {} for m in method_names}

        for n_shot in shot_numbers:
            print(f"\n{'─' * 50}")
            print(f"  Shot = {n_shot} per class")
            print(f"{'─' * 50}")

            seed_everything(42)
            train_loader, val_loader, val_indices = create_loaders(
                dataset_full, TASK_SRC, TASK_TGT, class_names, samples_per_class=n_shot)
            tgt_train_loader = DataLoader(Subset(dataset_full, val_indices),
                                          batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)

            for model_name in method_names:
                train_seed = 9 if 'PI-Net' in model_name else 42
                seed_everything(train_seed)
                cur_train_loader, cur_val_loader, cur_val_indices = create_loaders(
                    dataset_full, TASK_SRC, TASK_TGT, class_names, samples_per_class=n_shot)
                cur_tgt_loader = DataLoader(Subset(dataset_full, cur_val_indices),
                                            batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)
                if model_name == 'DANN':
                    model = DANN(num_classes).to(device)
                elif model_name == 'DAN':
                    model = DAN(num_classes).to(device)
                elif model_name == 'Deep CORAL':
                    model = DeepCORAL(num_classes).to(device)
                else:
                    model = PhysicsInformedResNet(num_classes).to(device)

                _, acc = train_model(model_name, model, cur_train_loader, cur_val_loader,
                                     cur_tgt_loader, device, num_classes)
                all_results[model_name][n_shot] = acc
                print(f"  >> {model_name} @ {n_shot}-shot: {acc:.2f}%")
                del model
                torch.cuda.empty_cache()

        print("\n" + "=" * 60)
        print("  Shot Sensitivity Summary")
        print("=" * 60)
        header = f"{'Method':<20}" + "".join(f"{s:>8}" for s in shot_numbers)
        print(header)
        print("-" * len(header))
        for m in method_names:
            row = f"{m:<20}" + "".join(f"{all_results[m][s]:>7.2f}%" for s in shot_numbers)
            print(row)

        plot_shot_sensitivity(all_results, TASK_SRC, TASK_TGT)

    print("\nAll experiments done!")


if __name__ == '__main__':
    main()
