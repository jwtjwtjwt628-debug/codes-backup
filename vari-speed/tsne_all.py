import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 基础配置
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 
sns.set_style("ticks")

# =====================================================================
# 🌟 网络结构 (必须与训练时完全一致)
# =====================================================================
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
        resnet = models.resnet18(weights=None)
        self.features_early = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1, resnet.layer2)
        self.layer3, self.asc3 = resnet.layer3, ASC_Block(256) 
        self.layer4, self.idtfa = resnet.layer4, ID_TFA() 
        self.avgpool, self.fc = nn.AdaptiveAvgPool2d((1, 1)), nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.idtfa(self.layer4(self.asc3(self.layer3(self.features_early(x)))))
        return self.fc(torch.flatten(self.avgpool(x), 1))

# =====================================================================
# 🌟 核心功能函数
# =====================================================================
def extract_features(model, dataloader, device):
    model.eval()
    features, labels_list = [], []
    # 提取倒数第二层 (AvgPool后) 的 512 维特征
    extraction_layer = nn.Sequential(*list(model.children())[:-1])
    with torch.no_grad():
        for inputs, labels in dataloader:
            out = extraction_layer(inputs.to(device)).view(inputs.size(0), -1)
            features.append(out.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.concatenate(features), np.concatenate(labels_list)

def plot_tsne(features_2d, labels, class_names, title, save_path):
    plt.figure(figsize=(8, 6))
    palette = sns.color_palette("Set1", len(class_names))
    sns.scatterplot(
        x=features_2d[:, 0], y=features_2d[:, 1],
        hue=[class_names[i] for i in labels],
        palette=palette, s=50, alpha=0.6, edgecolor=None
    )
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='类别')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# =====================================================================
# 🌟 执行主循环
# =====================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conditions = ['A', 'B', 'C', 'D']
    data_dir = './dataset_image'
    output_dir = './tsne_results'
    os.makedirs(output_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)

    # 遍历所有任务
    for src in conditions:
        for tgt in conditions:
            # 权重文件命名规则：pinet_A_D.pth (请确保你的文件夹下有这些文件)
            weight_path = f'pinet_{src}_{tgt}.pth'
            
            if not os.path.exists(weight_path):
                print(f"⚠️ 跳过任务 {src}->{tgt}: 未找到权重文件 {weight_path}")
                continue

            print(f"🎨 正在处理任务: {src} -> {tgt}")
            
            # 1. 加载模型
            model = PhysicsInformedResNet(num_classes=5).to(device)
            model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
            
            # 2. 准备目标域数据
            tgt_indices = [i for i, (p, _) in enumerate(full_dataset.samples) if f"-{tgt}-" in os.path.basename(p)]
            dataloader = DataLoader(Subset(full_dataset, tgt_indices), batch_size=32, shuffle=False)
            
            # 3. 提取并降维
            features, labels = extract_features(model, dataloader, device)
            features = StandardScaler().fit_transform(features) # 标准化显著提升聚类质量
            
            tsne = TSNE(n_components=2, perplexity=50, n_iter=2000, init='pca', random_state=42)
            features_2d = tsne.fit_transform(features)
            
            # 4. 绘图
            title = f"PI-Net 特征聚类 ({src} $\\rightarrow$ {tgt})"
            save_path = os.path.join(output_dir, f"tsne_{src}_{tgt}.png")
            plot_tsne(features_2d, labels, full_dataset.classes, title, save_path)

    print(f"✅ 全矩阵 t-SNE 绘图完成！结果保存在: {output_dir}")

if __name__ == '__main__':
    main()