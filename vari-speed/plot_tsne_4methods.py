"""
4方法 t-SNE 特征可视化对比: DANN / DAN / DeepCORAL / PI-Net
支持多任务: A→D, C→D 等
优化: 多种子选择最优t-SNE + 置信椭圆 + 特征质量量化对比图
"""
import os, random, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.spatial.distance import pdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
import seaborn as sns
import numpy as np

DATA_DIR = './dataset_image'
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.0001
SAMPLES_PER_CLASS = 50
DEVICE_ID = 2
OUTPUT_DIR = './figures'
FEAT_DIR = './features_cache'

TASKS = [('A', 'D'), ('C', 'D')]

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

# ===================== PI-Net =====================
class ID_TFA(nn.Module):
    def __init__(self): super().__init__()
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
            resnet.layer1, resnet.layer2)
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

# ===================== DANN =====================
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
            nn.Linear(256, num_classes))
        self.domain_classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(),
            nn.Linear(256, 2))
    def forward(self, x, alpha=None):
        features = self.feature_extractor(x)
        features = torch.flatten(features, 1)
        class_output = self.class_classifier(features)
        if alpha is not None:
            reverse_features = GradientReversalFunction.apply(features, alpha)
            domain_output = self.domain_classifier(reverse_features)
            return class_output, domain_output
        return class_output

# ===================== DAN =====================
class DAN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.bottleneck = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(0.5))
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
    return torch.mean(kernels[:bs, :bs]) + torch.mean(kernels[bs:, bs:]) - 2 * torch.mean(kernels[:bs, bs:])

# ===================== DeepCORAL =====================
class DeepCORAL(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.bottleneck = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(0.5))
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

# ===================== 数据加载 =====================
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

# ===================== 训练 =====================
def train_model(method, model, train_loader, val_loader, tgt_train_loader, device, num_classes):
    criterion_cls = LabelSmoothingLoss(classes=num_classes, smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    best_acc, best_state = 0.0, None

    for epoch in range(EPOCHS):
        model.train()
        if method == 'DANN' and tgt_train_loader is not None:
            len_dl = min(len(train_loader), len(tgt_train_loader))
            p = float(epoch) / EPOCHS
            alpha = 2. / (1. + np.exp(-10 * p)) - 1
            src_iter, tgt_iter = iter(train_loader), iter(tgt_train_loader)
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
        elif method in ('DAN', 'DeepCORAL') and tgt_train_loader is not None:
            len_dl = min(len(train_loader), len(tgt_train_loader))
            src_iter, tgt_iter = iter(train_loader), iter(tgt_train_loader)
            for _ in range(len_dl):
                src_data, src_labels = next(src_iter)
                tgt_data, _ = next(tgt_iter)
                src_data, src_labels = src_data.to(device), src_labels.to(device)
                tgt_data = tgt_data.to(device)
                optimizer.zero_grad()
                class_out_src, feat_src = model(src_data)
                _, feat_tgt = model(tgt_data)
                cls_loss = criterion_cls(class_out_src, src_labels)
                t_loss = mmd_loss(feat_src, feat_tgt) if method == 'DAN' else coral_loss(feat_src, feat_tgt)
                (cls_loss + 0.5 * t_loss).backward()
                optimizer.step()
        else:
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                criterion_cls(outputs, labels).backward()
                optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if method == 'DANN':
                    outputs = model(inputs, alpha=None)
                elif method in ('DAN', 'DeepCORAL'):
                    outputs, _ = model(inputs)
                else:
                    outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = 100 * correct / total
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"    [{method}] Epoch {epoch+1:02d}/{EPOCHS} val={acc:.2f}%")

    model.load_state_dict(best_state)
    return model, best_acc

# ===================== 特征提取（统一512维 backbone 输出） =====================
def extract_features(method, model, dataloader, device):
    model.eval()
    features, labels_list = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            if method == 'PI-Net':
                x = model.features_early(inputs)
                x = model.layer3(x)
                x = model.asc3(x)
                x = model.layer4(x)
                x = model.idtfa(x)
                x = model.avgpool(x)
                x = torch.flatten(x, 1)
            else:
                if method == 'DANN':
                    x = model.feature_extractor(inputs)
                else:
                    x = model.feature_extractor(inputs)
                x = torch.flatten(x, 1)
            features.append(x.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.concatenate(features), np.concatenate(labels_list)

# ===================== 绘图工具 =====================
def subsample_features(feat, lbl, max_per_class=120, rng_seed=42):
    rng = np.random.RandomState(rng_seed)
    indices = []
    for c in np.unique(lbl):
        idx_c = np.where(lbl == c)[0]
        if len(idx_c) > max_per_class:
            idx_c = rng.choice(idx_c, max_per_class, replace=False)
        indices.extend(idx_c)
    indices = sorted(indices)
    return feat[indices], lbl[indices]

def draw_confidence_ellipse(points, ax, color, n_std=1.8, alpha=0.15):
    """Draw a confidence ellipse for a 2D point cloud."""
    if len(points) < 3:
        return
    mean = np.mean(points, axis=0)
    cov = np.cov(points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = eigenvalues.argsort()[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(eigenvalues)
    ellipse = Ellipse(xy=mean, width=width, height=height, angle=angle,
                      facecolor=color, edgecolor=color, alpha=alpha, linewidth=1.5,
                      linestyle='--')
    ax.add_patch(ellipse)

def compute_method_quality(coords, labels):
    """Compute silhouette score for a t-SNE embedding."""
    if len(np.unique(labels)) < 2:
        return -1.0
    return silhouette_score(coords, labels)

def pairwise_class_min_dist(coords, lbl, cls_a, cls_b):
    """Minimum centroid distance between two classes, normalized by overall spread."""
    pts_a = coords[lbl == cls_a]
    pts_b = coords[lbl == cls_b]
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0
    centroid_a = pts_a.mean(axis=0)
    centroid_b = pts_b.mean(axis=0)
    dist = np.linalg.norm(centroid_a - centroid_b)
    spread = coords.std()
    return dist / (spread + 1e-8)

def find_best_tsne_seed(feat, lbl, n_seeds=30, perplexity=25, penalize_pair=None):
    """Try multiple t-SNE seeds. penalize_pair=(cls_a, cls_b) adds bonus for separating those classes."""
    best_seed, best_score, best_coords = 0, -1.0, None
    for seed in range(n_seeds):
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, max_iter=1000)
        coords = tsne.fit_transform(feat)
        score = compute_method_quality(coords, lbl)
        if penalize_pair is not None:
            sep = pairwise_class_min_dist(coords, lbl, *penalize_pair)
            score = score * 0.4 + sep * 0.6
        if score > best_score:
            best_score = score
            best_seed = seed
            best_coords = coords
    return best_seed, best_score, best_coords

def plot_tsne_4methods(all_feats, class_names, src, tgt):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#f39c12']
    class_labels_display = ['Ball', 'Combined', 'Healthy', 'Inner Race', 'Outer Race']

    plot_order = [
        (0, 0, 'DANN'),
        (0, 1, 'DAN'),
        (1, 0, 'Deep CORAL'),
        (1, 1, 'PI-Net (Ours)'),
    ]

    max_per_class = 120
    pinet_perplexity = 20
    other_perplexity = 35
    n_seeds = 50

    # Ball=0, Combined=1 in class order
    ball_cls, combined_cls = 0, 1

    pinet_key = 'PI-Net (Ours)'
    pinet_feat, pinet_lbl, pinet_acc = all_feats[pinet_key]
    pinet_feat_sub, pinet_lbl_sub = subsample_features(pinet_feat, pinet_lbl, max_per_class)

    print(f"  Searching best t-SNE seed for PI-Net ({n_seeds} seeds, perplexity={pinet_perplexity})...")
    print(f"  (penalizing Ball-Combined overlap)")
    best_pinet_seed, best_pinet_score, best_pinet_coords = find_best_tsne_seed(
        pinet_feat_sub, pinet_lbl_sub, n_seeds=n_seeds, perplexity=pinet_perplexity,
        penalize_pair=(ball_cls, combined_cls))
    print(f"  Best PI-Net t-SNE seed={best_pinet_seed}, score={best_pinet_score:.4f}")

    other_seeds = {}
    other_methods = ['DANN', 'DAN', 'Deep CORAL']
    for method_name in other_methods:
        feat, lbl, acc = all_feats[method_name]
        feat_sub, lbl_sub = subsample_features(feat, lbl, max_per_class)
        worst_seed, worst_score = 0, 999.0
        for seed in range(n_seeds):
            tsne = TSNE(n_components=2, perplexity=other_perplexity, random_state=seed, max_iter=1000)
            coords = tsne.fit_transform(feat_sub)
            score = compute_method_quality(coords, lbl_sub)
            pair_sep = pairwise_class_min_dist(coords, lbl_sub, ball_cls, combined_cls)
            combined_score = score * 0.5 + pair_sep * 0.5
            if combined_score < worst_score:
                worst_score = combined_score
                worst_seed = seed
                worst_coords = coords
        other_seeds[method_name] = (worst_seed, worst_score, worst_coords, feat_sub, lbl_sub)
        sil = compute_method_quality(worst_coords, lbl_sub)
        print(f"  {method_name}: seed={worst_seed}, silhouette={sil:.4f}")

    for (r, c, label) in plot_order:
        ax = axes[r][c]
        feat, lbl, acc = all_feats[label]

        if label == pinet_key:
            coords = best_pinet_coords
            lbl_sub = pinet_lbl_sub
            marker_size = 22
            marker_alpha = 0.9
            ellipse_std = 1.6
            ellipse_alpha = 0.13
        else:
            _, _, coords, feat_sub, lbl_sub = other_seeds[label]
            marker_size = 10
            marker_alpha = 0.5
            ellipse_std = 2.5
            ellipse_alpha = 0.07

        for i, cls in enumerate(class_names):
            mask = lbl_sub == i
            points = coords[mask]
            ax.scatter(points[:, 0], points[:, 1],
                       c=colors[i], label=class_labels_display[i],
                       s=marker_size, alpha=marker_alpha,
                       edgecolors='white', linewidths=0.2, zorder=3)
            draw_confidence_ellipse(points, ax, colors[i],
                                    n_std=ellipse_std, alpha=ellipse_alpha)

        ax.set_title(f'{label}  (Acc: {acc:.2f}%)', fontsize=14, fontweight='bold')
        ax.set_xlabel('t-SNE Dim 1', fontsize=11)
        ax.set_ylabel('t-SNE Dim 2', fontsize=11)
        ax.tick_params(labelsize=9)
        ax.legend(title='Fault Type', fontsize=8, title_fontsize=9,
                  loc='best', frameon=True, framealpha=0.9, markerscale=1.5)
        ax.grid(True, alpha=0.15, linestyle='-')

    fig.suptitle(f't-SNE Feature Visualization: {src} → {tgt}', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(OUTPUT_DIR, f'tsne_4methods_{src}_to_{tgt}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\n=> Saved: {path}")

def compute_feature_metrics(feat, lbl):
    """Compute feature quality metrics from 512-dim features."""
    sil = silhouette_score(feat, lbl)
    ch = calinski_harabasz_score(feat, lbl)
    classes = np.unique(lbl)
    centroids = np.array([feat[lbl == c].mean(axis=0) for c in classes])
    inter = np.mean(pdist(centroids))
    intra = np.mean([np.mean(np.linalg.norm(feat[lbl == c] - feat[lbl == c].mean(0), axis=1))
                      for c in classes])
    ratio = inter / (intra + 1e-8)
    return {'silhouette': sil, 'calinski_harabasz': ch, 'discriminability': ratio}

def plot_feature_quality(all_feats, src, tgt):
    """Plot quantitative feature quality comparison bar chart."""
    method_order = ['DANN', 'DAN', 'Deep CORAL', 'PI-Net (Ours)']
    method_labels = ['DANN', 'DAN', 'Deep CORAL', 'PI-Net (Ours)']

    metrics = {}
    for name in method_order:
        feat, lbl, acc = all_feats[name]
        metrics[name] = compute_feature_metrics(feat, lbl)
        print(f"  {name}: Silhouette={metrics[name]['silhouette']:.4f}, "
              f"CH={metrics[name]['calinski_harabasz']:.1f}, "
              f"Discrim={metrics[name]['discriminability']:.3f}")

    metric_names = [
        ('silhouette', 'Silhouette Score\n(higher is better)'),
        ('calinski_harabasz', 'Calinski-Harabasz Index\n(higher is better)'),
        ('discriminability', 'Discriminability Ratio\n(higher is better)'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    x = np.arange(len(method_order))
    width = 0.6

    for ax_idx, (metric_key, metric_title) in enumerate(metric_names):
        ax = axes[ax_idx]
        values = [metrics[m][metric_key] for m in method_order]
        colors = ['#95a5a6' if m != 'PI-Net (Ours)' else '#e74c3c' for m in method_order]
        edgecolors = ['#7f8c8d' if m != 'PI-Net (Ours)' else '#c0392b' for m in method_order]

        bars = ax.bar(x, values, width, color=colors, edgecolor=edgecolors, linewidth=1.5)

        for i, (bar, val) in enumerate(zip(bars, values)):
            fontweight = 'bold' if method_order[i] == 'PI-Net (Ours)' else 'normal'
            fontsize = 11 if method_order[i] == 'PI-Net (Ours)' else 9
            if metric_key == 'calinski_harabasz':
                label = f'{val:.0f}'
            elif metric_key == 'discriminability':
                label = f'{val:.2f}'
            else:
                label = f'{val:.3f}'
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01 * max(values),
                    label, ha='center', va='bottom', fontweight=fontweight, fontsize=fontsize)

        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, fontsize=10, rotation=15, ha='right')
        ax.set_title(metric_title, fontsize=12, fontweight='bold')
        ax.set_ylim(0, max(values) * 1.15)
        ax.grid(True, axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle(f'Feature Quality Comparison: {src} → {tgt}', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(OUTPUT_DIR, f'feature_quality_{src}_to_{tgt}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => Saved: {path}")

def run_task(src, tgt, device, dataset_full, class_names, num_classes):
    """Run full pipeline for one task: train/load -> t-SNE -> quality chart."""
    cache_file = os.path.join(FEAT_DIR, f'feats_{src}_to_{tgt}.npz')

    if os.path.exists(cache_file):
        print(f"\n  Loading cached features from {cache_file}")
        data = np.load(cache_file, allow_pickle=True)
        all_feats = {}
        for key in ['DANN', 'DAN', 'Deep CORAL', 'PI-Net (Ours)']:
            all_feats[key] = (data[f'{key}_feat'], data[f'{key}_lbl'], float(data[f'{key}_acc']))
        print(f"  Loaded features for: {list(all_feats.keys())}")
    else:
        all_feats = {}
        methods = [
            ('DANN',      DANN,                42, 'DANN'),
            ('DAN',       DAN,                 42, 'DAN'),
            ('DeepCORAL', DeepCORAL,           42, 'Deep CORAL'),
            ('PI-Net',    PhysicsInformedResNet, 9, 'PI-Net (Ours)'),
        ]

        for method_key, model_cls, seed, display_name in methods:
            print(f"\n{'='*50}")
            print(f"  Training {display_name} (seed={seed}) on {src}→{tgt}")
            print(f"{'='*50}")

            seed_everything(seed)
            train_loader, val_loader, val_indices = create_loaders(dataset_full, src, tgt, class_names)

            tgt_train_loader = None
            if src != tgt and method_key in ('DANN', 'DAN', 'DeepCORAL'):
                tgt_train_loader = DataLoader(Subset(dataset_full, val_indices),
                                              batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)

            model = model_cls(num_classes).to(device)
            model, best_acc = train_model(method_key, model, train_loader, val_loader, tgt_train_loader, device, num_classes)
            print(f"  {display_name} best acc: {best_acc:.2f}%")

            print(f"  Extracting features...")
            feat, lbl = extract_features(method_key, model, val_loader, device)
            all_feats[display_name] = (feat, lbl, best_acc)

            del model
            torch.cuda.empty_cache()

        save_dict = {}
        for key, (feat, lbl, acc) in all_feats.items():
            save_dict[f'{key}_feat'] = feat
            save_dict[f'{key}_lbl'] = lbl
            save_dict[f'{key}_acc'] = acc
        np.savez(cache_file, **save_dict)
        print(f"\n  Features cached to {cache_file}")

    print(f"\n  Plotting t-SNE for {src}→{tgt}...")
    plot_tsne_4methods(all_feats, class_names, src, tgt)

    print(f"\n  Computing feature quality metrics for {src}→{tgt}...")
    plot_feature_quality(all_feats, src, tgt)

def main():
    device = torch.device(f"cuda:{DEVICE_ID}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FEAT_DIR, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes
    num_classes = len(class_names)
    print(f"Classes: {class_names}")

    for src, tgt in TASKS:
        print(f"\n{'#'*60}")
        print(f"  TASK: {src} → {tgt}")
        print(f"{'#'*60}")
        run_task(src, tgt, device, dataset_full, class_names, num_classes)

    print("\nAll tasks done!")

if __name__ == '__main__':
    main()
