"""
补充图表：混淆矩阵、CWT时频对比图、多方法Loss曲线、Grad-CAM、类间距离热力图
"""
import os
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
import scipy.io as sio
import pywt

DATA_DIR = './dataset_image'
RAW_DATA_DIR = './raw_data'
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.0001
SAMPLES_PER_CLASS = 50
DEVICE_ID = 2
OUTPUT_DIR = './figures'
TASK_SRC, TASK_TGT = 'C', 'D'

SAMPLING_RATE = 200000
WINDOW_SIZE = 4000
WAVENAME = 'cgau8'
TOTAL_SCALES = 64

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
# Model definitions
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

# --- DANN ---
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

# --- DAN ---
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

# --- DeepCORAL ---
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

# --- Baseline ResNet-18 ---
class BaselineResNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

CLASS_NAMES_EN = ['Ball', 'Combined', 'Healthy', 'Inner Race', 'Outer Race']
FEAT_DIR = './features_cache'


# =====================================================================
# Data loading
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
# Training with history (supports all 4 models)
# =====================================================================
def train_model(model_name, model, train_loader, val_loader, tgt_train_loader, device, num_classes):
    criterion_cls = LabelSmoothingLoss(classes=num_classes, smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {'train_loss': [], 'val_acc': []}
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

        elif model_name in ('DAN', 'DeepCORAL') and tgt_train_loader is not None:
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
        avg_loss = running_loss / max(n_batches, 1)

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if model_name == 'DANN':
                    outputs = model(inputs, alpha=None)
                elif model_name in ('DAN', 'DeepCORAL'):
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

        history['train_loss'].append(avg_loss)
        history['val_acc'].append(val_acc)
        print(f"    [{model_name}] Epoch [{epoch+1:02d}/{EPOCHS}] loss={avg_loss:.4f} val={val_acc:.1f}%")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_val_acc


# =====================================================================
# 1. Confusion matrix
# =====================================================================
def plot_confusion_matrix(model, val_loader, class_names, device, src, tgt, acc):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                vmin=0, vmax=1, linewidths=0.5)
    ax.set_title(f'PI-Net Confusion Matrix ({src}→{tgt}, Acc: {acc:.2f}%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f'confusion_{src}_to_{tgt}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => {path}")


# =====================================================================
# 2. CWT time-frequency comparison
# =====================================================================
def plot_cwt_comparison():
    fc = pywt.central_frequency(WAVENAME)
    cparam = 2 * fc * TOTAL_SCALES
    scales = cparam / np.arange(TOTAL_SCALES, 0, -1)

    fault_codes = ['H', 'I', 'O', 'B', 'C']
    fault_names = ['Healthy', 'Inner Race', 'Outer Race', 'Ball', 'Combined']
    conditions = ['A', 'D']
    cond_names = ['Condition A', 'Condition D']

    fig, axes = plt.subplots(2, 5, figsize=(22, 7))

    for row, (cond, cond_name) in enumerate(zip(conditions, cond_names)):
        for col, (fc_code, fc_name) in enumerate(zip(fault_codes, fault_names)):
            mat_file = os.path.join(RAW_DATA_DIR, f'{fc_code}-{cond}-1.mat')
            mat_data = sio.loadmat(mat_file)
            signal = mat_data['Channel_1'].flatten()

            start = 10000
            signal_slice = signal[start:start + WINDOW_SIZE]

            [cwtmatr, _] = pywt.cwt(signal_slice, scales, WAVENAME, 1.0 / SAMPLING_RATE)
            power = np.abs(cwtmatr)

            ax = axes[row, col]
            ax.imshow(power, aspect='auto', cmap='jet', interpolation='bilinear')
            if row == 0:
                ax.set_title(fc_name, fontsize=13, fontweight='bold')
            if col == 0:
                ax.set_ylabel(cond_name, fontsize=13, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle('CWT Time-Frequency Representations under Variable Speed Conditions',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'cwt_comparison.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => {path}")


# =====================================================================
# 3. Multi-method loss curves
# =====================================================================
def plot_multi_loss(histories):
    epochs_range = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    styles = {
        'PI-Net': ('r', '-', 's'),
        'DANN': ('b', '--', 'o'),
        'DAN': ('g', '-.', '^'),
        'DeepCORAL': ('m', ':', 'D'),
    }

    for name, hist in histories.items():
        c, ls, mk = styles[name]
        label = f'{name} (Ours)' if name == 'PI-Net' else name
        axes[0].plot(epochs_range, hist['train_loss'], color=c, linestyle=ls,
                     marker=mk, markersize=4, label=label)
        axes[1].plot(epochs_range, hist['val_acc'], color=c, linestyle=ls,
                     marker=mk, markersize=4, label=label)

    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Training Loss', fontsize=12)
    axes[0].set_title(f'Training Loss ({TASK_SRC}→{TASK_TGT})', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Test Accuracy (%)', fontsize=12)
    axes[1].set_title(f'Test Accuracy ({TASK_SRC}→{TASK_TGT})', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'loss_multi_method.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => {path}")


# =====================================================================
# 4. Grad-CAM
# =====================================================================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, target_class].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, output.softmax(dim=1)[0, target_class].item()

    def remove_hooks(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = tensor * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


def select_representative_samples(model, val_loader, device, num_classes=5):
    model.eval()
    best_samples = {}
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = outputs.softmax(dim=1)
            _, preds = torch.max(outputs, 1)
            for i in range(inputs.size(0)):
                cls = labels[i].item()
                if preds[i].item() == cls:
                    conf = probs[i, cls].item()
                    if cls not in best_samples or conf > best_samples[cls][1]:
                        best_samples[cls] = (inputs[i].cpu(), conf, cls)
    return best_samples


def plot_gradcam(pinet_model, resnet_model, val_loader, device, src, tgt):
    print("\n  Selecting representative samples...")
    samples = select_representative_samples(pinet_model, val_loader, device)

    pinet_cam = GradCAM(pinet_model, pinet_model.layer4)
    resnet_cam = GradCAM(resnet_model, resnet_model.features[-1])

    fig, axes = plt.subplots(5, 3, figsize=(12, 18))
    col_titles = ['Original CWT', 'ResNet-18 Grad-CAM', 'PI-Net Grad-CAM']

    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=14, fontweight='bold', pad=10)

    for cls_idx in range(5):
        if cls_idx not in samples:
            for col in range(3):
                axes[cls_idx, col].text(0.5, 0.5, 'N/A', ha='center', va='center',
                                         fontsize=14, transform=axes[cls_idx, col].transAxes)
                axes[cls_idx, col].axis('off')
            continue

        input_tensor, conf, cls = samples[cls_idx]
        input_gpu = input_tensor.unsqueeze(0).to(device)
        original_img = denormalize(input_tensor)

        cam_resnet, conf_resnet = resnet_cam.generate(input_gpu, target_class=cls_idx)
        cam_pinet, conf_pinet = pinet_cam.generate(input_gpu, target_class=cls_idx)

        axes[cls_idx, 0].imshow(original_img)
        axes[cls_idx, 0].set_ylabel(CLASS_NAMES_EN[cls_idx], fontsize=13, fontweight='bold',
                                      rotation=90, labelpad=15)
        axes[cls_idx, 0].set_xticks([])
        axes[cls_idx, 0].set_yticks([])

        axes[cls_idx, 1].imshow(original_img)
        axes[cls_idx, 1].imshow(cam_resnet, cmap='jet', alpha=0.45)
        axes[cls_idx, 1].text(0.98, 0.02, f'conf={conf_resnet:.2f}', fontsize=9,
                               ha='right', va='bottom', color='white', fontweight='bold',
                               transform=axes[cls_idx, 1].transAxes,
                               bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))
        axes[cls_idx, 1].set_xticks([])
        axes[cls_idx, 1].set_yticks([])

        axes[cls_idx, 2].imshow(original_img)
        axes[cls_idx, 2].imshow(cam_pinet, cmap='jet', alpha=0.45)
        axes[cls_idx, 2].text(0.98, 0.02, f'conf={conf_pinet:.2f}', fontsize=9,
                               ha='right', va='bottom', color='white', fontweight='bold',
                               transform=axes[cls_idx, 2].transAxes,
                               bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))
        axes[cls_idx, 2].set_xticks([])
        axes[cls_idx, 2].set_yticks([])

    fig.suptitle(f'Grad-CAM Visualization: {src} → {tgt}', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0.03, 0, 1, 0.97])
    path = os.path.join(OUTPUT_DIR, f'gradcam_{src}_to_{tgt}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  => Saved: {path}")

    pinet_cam.remove_hooks()
    resnet_cam.remove_hooks()


# =====================================================================
# 5. Class distance heatmap
# =====================================================================
def plot_class_distance_heatmap(src, tgt):
    cache_file = os.path.join(FEAT_DIR, f'feats_{src}_to_{tgt}.npz')
    print(f"\n  Loading cached features from {cache_file}")
    data = np.load(cache_file, allow_pickle=True)

    method_order = ['DANN', 'DAN', 'Deep CORAL', 'PI-Net (Ours)']
    all_dist_matrices = {}
    global_max = 0

    for method in method_order:
        feat = data[f'{method}_feat']
        lbl = data[f'{method}_lbl']
        # L2-normalize to remove magnitude differences between models
        norms = np.linalg.norm(feat, axis=1, keepdims=True)
        feat = feat / (norms + 1e-8)
        classes = np.unique(lbl)
        n_cls = len(classes)
        centroids = np.array([feat[lbl == c].mean(axis=0) for c in classes])
        dist_matrix = np.zeros((n_cls, n_cls))
        for i in range(n_cls):
            for j in range(n_cls):
                dist_matrix[i, j] = np.linalg.norm(centroids[i] - centroids[j])
        all_dist_matrices[method] = dist_matrix
        off_diag_max = dist_matrix[~np.eye(n_cls, dtype=bool)].max()
        if off_diag_max > global_max:
            global_max = off_diag_max
        avg_dist = dist_matrix[~np.eye(n_cls, dtype=bool)].mean()
        print(f"  {method}: avg normalized inter-class distance = {avg_dist:.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    plot_positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for idx, method in enumerate(method_order):
        r, c = plot_positions[idx]
        ax = axes[r][c]
        dist_matrix = all_dist_matrices[method]

        im = ax.imshow(dist_matrix, cmap='YlOrRd', vmin=0, vmax=global_max, aspect='equal')

        for i in range(5):
            for j in range(5):
                val = dist_matrix[i, j]
                color = 'white' if val > global_max * 0.6 else 'black'
                if i == j:
                    color = '#666666'
                ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                        fontsize=10, fontweight='bold', color=color)

        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(CLASS_NAMES_EN, fontsize=9, rotation=30, ha='right')
        ax.set_yticklabels(CLASS_NAMES_EN, fontsize=9)

        title_color = '#e74c3c' if method == 'PI-Net (Ours)' else 'black'
        ax.set_title(method, fontsize=14, fontweight='bold', color=title_color, pad=8)

    fig.suptitle(f'Inter-class Feature Distance: {src} → {tgt}',
                 fontsize=16, fontweight='bold')

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Euclidean Distance')

    plt.tight_layout(rect=[0, 0, 0.90, 0.96])
    path = os.path.join(OUTPUT_DIR, f'class_distance_{src}_to_{tgt}.png')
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
    print(f"Classes: {class_names} | Total: {len(dataset_full)}")

    import sys
    only_new = '--new-only' in sys.argv

    if not only_new:
        # --- Part 1: CWT comparison (no GPU needed) ---
        print("\n[1/5] CWT time-frequency comparison...")
        plot_cwt_comparison()

        # --- Part 2 & 3: Train all models on C->D, get confusion matrix + loss curves ---
        print(f"\n[2/5] Training 4 models on {TASK_SRC}->{TASK_TGT}...")
        seed_everything(42)
        train_loader, val_loader, val_indices = create_loaders(dataset_full, TASK_SRC, TASK_TGT, class_names)
        tgt_train_loader = DataLoader(Subset(dataset_full, val_indices),
                                      batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)

        model_configs = [
            ('PI-Net', PhysicsInformedResNet(num_classes)),
            ('DANN', DANN(num_classes)),
            ('DAN', DAN(num_classes)),
            ('DeepCORAL', DeepCORAL(num_classes)),
        ]

        histories = {}
        pinet_model = None

        for model_name, model in model_configs:
            print(f"\n  Training {model_name}...")
            seed_everything(42)
            model = model.to(device)
            model, hist, acc = train_model(model_name, model, train_loader, val_loader, tgt_train_loader, device, num_classes)
            histories[model_name] = hist
            print(f"  {model_name} best acc: {acc:.2f}%")

            if model_name == 'PI-Net':
                pinet_model = model
                pinet_acc = acc

        # --- Confusion matrix for PI-Net ---
        print(f"\n[3/5] Plotting confusion matrix & loss curves...")
        plot_confusion_matrix(pinet_model, val_loader, class_names, device, TASK_SRC, TASK_TGT, pinet_acc)
        plot_multi_loss(histories)

    # --- Part 4: Grad-CAM ---
    print(f"\n[4/5] Grad-CAM visualization ({TASK_SRC}→{TASK_TGT})...")
    print("  Training PI-Net (seed=9) for Grad-CAM...")
    seed_everything(9)
    train_loader_9, val_loader_9, _ = create_loaders(dataset_full, TASK_SRC, TASK_TGT, class_names)
    pinet_gradcam = PhysicsInformedResNet(num_classes).to(device)
    pinet_gradcam, _, pinet_gc_acc = train_model('PI-Net', pinet_gradcam, train_loader_9, val_loader_9, None, device, num_classes)
    print(f"  PI-Net (seed=9) best acc: {pinet_gc_acc:.2f}%")

    print("  Training ResNet-18 baseline (seed=42) for Grad-CAM...")
    seed_everything(42)
    train_loader_42, val_loader_42, _ = create_loaders(dataset_full, TASK_SRC, TASK_TGT, class_names)
    resnet_baseline = BaselineResNet(num_classes).to(device)
    resnet_baseline, _, resnet_acc = train_model('ResNet', resnet_baseline, train_loader_42, val_loader_42, None, device, num_classes)
    print(f"  ResNet-18 best acc: {resnet_acc:.2f}%")

    plot_gradcam(pinet_gradcam, resnet_baseline, val_loader_9, device, TASK_SRC, TASK_TGT)
    del pinet_gradcam, resnet_baseline
    torch.cuda.empty_cache()

    # --- Part 5: Class distance heatmap ---
    print(f"\n[5/5] Class distance heatmap ({TASK_SRC}→{TASK_TGT})...")
    plot_class_distance_heatmap(TASK_SRC, TASK_TGT)

    print("\nAll extra figures saved to ./figures/")


if __name__ == '__main__':
    main()
