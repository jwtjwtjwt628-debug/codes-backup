import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 解决 Matplotlib/Pandas 中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# =====================================================================
# 🌟 第一部分：网络结构定义 (供加载权重使用)
# =====================================================================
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
# 🌟 第二部分：特征提取引擎
# =====================================================================
def extract_features(model, dataloader, device):
    """扒开网络的最后全连接层，提取 512 维的深层特征"""
    model.eval()
    features = []
    labels_list = []
    
    # 临时把最后一层 fc 砍掉，直接输出 avgpool 后的 512 维特征
    extraction_layer = nn.Sequential(*list(model.children())[:-1])
    extraction_layer.to(device)
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            # 输出形状 [B, 512, 1, 1]
            out = extraction_layer(inputs)
            # 展平为 [B, 512]
            out = out.view(out.size(0), -1) 
            features.append(out.cpu().numpy())
            labels_list.append(labels.numpy())
            
    return np.concatenate(features), np.concatenate(labels_list)

# =====================================================================
# 🌟 第三部分：主函数 (加载数据 -> 提特征 -> t-SNE降维 -> 画图)
# =====================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🎨 正在生成顶刊级别 t-SNE 特征聚类图...")

    # 1. 加载数据 (只看目标域 D，看看模型在没见过的恶劣工况下，特征是否紧凑)
    DATA_DIR = './dataset_image'
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset.classes
    
    # 挑出所有目标工况 D 的测试集
    val_indices = [idx for idx, (path, _) in enumerate(dataset.samples) if "-D-" in os.path.basename(path)]
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=32, shuffle=False)

    print(f"📦 共找到 {len(val_indices)} 张目标域(D)图像，准备提取特征...")

    # 2. 加载你刚才保存的最强 PI-Net 权重
    model = PhysicsInformedResNet(num_classes=5)
    # 注意：加上 weights_only=True 是 PyTorch 2.6 的好习惯，且加载纯权重非常安全
    model.load_state_dict(torch.load('best_pinet_A2D.pth', map_location=device, weights_only=True))
    model.to(device)

    # 3. 提取高维特征
    print("⏳ 正在通过 PI-Net 提取 512 维物理特征...")
    features, labels = extract_features(model, val_loader, device)

    # 4. 执行 t-SNE 降维 (把 512 维压成 2 维坐标)
    print("⏳ 正在执行 t-SNE 降维运算 (约需10-30秒)...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    features_2d = tsne.fit_transform(features)

    # 5. 画出绝美散点图 (工业极简风)
    plt.figure(figsize=(9, 7))
    sns.set_style("ticks") # 采用无网格的极简风格，更显高级
    
    # 选用高对比度调色板 (学术界常用色)
    palette = sns.color_palette("Set1", len(class_names))
    
    scatter = sns.scatterplot(
        x=features_2d[:, 0], y=features_2d[:, 1],
        hue=[class_names[i] for i in labels],
        palette=palette,
        s=50,          # 点稍微放大
        alpha=0.6,    # 增加一点透明度防遮挡
        edgecolor=None, # 点加上白色描边，立体感更强
        linewidth=1.2
    )
    
    # 图表细节修饰
    plt.title('Feature Visualization (Target Domain: D)', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold')
    plt.ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold')
    
    # 优化图例
    plt.legend(title='Fault Classes', title_fontsize='13', fontsize='12', 
               loc='best', frameon=True, shadow=True)
    
    plt.tight_layout()
    
    # 🚨 6. 导出双格式：PNG 用来快速预览，SVG 用来插 Word/PPT
    plt.savefig('tsne_pinet_A2D.png', dpi=300)
    plt.savefig('tsne_pinet_A2D.svg', format='svg') # 矢量图，无限放大不失真
    
    print("✅ 绝美 t-SNE 聚类图已生成！")
    print("📁 预览版: tsne_pinet_A2D.png (适合手机查看)")
    print("📁 论文版: tsne_pinet_A2D.svg (适合插入 PPT 和 Word，无限高清)")

if __name__ == '__main__':
    main()