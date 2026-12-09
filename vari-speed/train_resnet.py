import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import time

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    # 第一步生成的图片存放路径
BATCH_SIZE = 32                 # 批次大小 (如果显存报错 OOM，请调小到 16 或 8)
EPOCHS = 10                     # 训练轮数
LR = 0.0001                   # 学习率
# ============================================

def main():
    # 1. 检查是否有可用的 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用的计算设备: {device}\n")

    # 2. 数据预处理流水线 (Data Transforms)
    # ResNet18 需要 224x224 的输入，且需要标准的 ImageNet 归一化参数
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])

    # 3. 加载数据集
    # ImageFolder 是个神器，它会自动把文件夹名字（Healthy, Inner_Race等）当成标签！
    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    num_classes = len(full_dataset.classes)
    print(f"📁 发现类别: {full_dataset.classes}")
    print(f"📊 总图片数量: {len(full_dataset)} 张")

    # 4. 划分训练集和验证集 (80% 训练，20% 盲测)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 5. 构建 ResNet-18 模型
    print("\n⏳ 正在加载预训练的 ResNet-18 模型...")
    # 使用在 ImageNet 上预训练的权重，这是迁移学习的精髓
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # 修改最后一层全连接层 (原本是输出 1000 类，我们改为输出我们的 5 类)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    model = model.to(device)

    # 6. 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 7. 开始训练循环
    print("\n🚀 开始训练...\n" + "="*50)
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # --- 训练阶段 ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        train_acc = 100 * correct_train / total_train

        # --- 验证/盲测阶段 ---
        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        val_acc = 100 * correct_val / total_val
        epoch_time = time.time() - start_time

        print(f"Epoch [{epoch+1:02d}/{EPOCHS:02d}] | Time: {epoch_time:.1f}s | "
              f"Train Loss: {running_loss/len(train_loader):.4f} | "
              f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    print("="*50)
    print("🎉 训练完成！你的变工况视觉诊断模型已经跑通了！")
    evaluate_and_plot_confusion_matrix(model, val_loader, full_dataset.classes, device)

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

def evaluate_and_plot_confusion_matrix(model, val_loader, class_names, device):
    print("\n📊 正在生成混淆矩阵...")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    # 将绝对数量转换为百分比形式 (可选，百分比更直观)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # 绘制热力图
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap="Blues", 
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title('变工况故障诊断混淆矩阵 (ResNet-18)', fontsize=16)
    plt.ylabel('真实标签 (True Label)', fontsize=14)
    plt.xlabel('预测标签 (Predicted Label)', fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 保存高清图片
    plt.savefig('confusion_matrix.png', dpi=300)
    print("✅ 混淆矩阵已保存为 'confusion_matrix.png'！")
    plt.show()

if __name__ == '__main__':
    main()
    