import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import time
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# 解决 Matplotlib 中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    
BATCH_SIZE = 32                 
EPOCHS = 10                     
LR = 0.0001  # 保持 1e-4 的小学习率，保护预训练权重                 
# ============================================

def evaluate_and_plot_confusion_matrix(model, val_loader, class_names, device):
    print("\n📊 正在对全新的 '-2.mat' 物理数据进行盲测并生成混淆矩阵...")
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
            
    cm = confusion_matrix(all_labels, all_preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap="Blues", 
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title('严谨物理隔离：变工况 (A->A) 故障诊断混淆矩阵', fontsize=16)
    plt.ylabel('真实标签 (True Label)', fontsize=14)
    plt.xlabel('预测标签 (Predicted Label)', fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plt.savefig('confusion_matrix_rigorous.png', dpi=300)
    print("✅ 混淆矩阵已保存为 'confusion_matrix_rigorous.png'！")
    plt.show()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用的计算设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = full_dataset.classes
    print(f"📁 发现类别: {class_names}")
    
    # ---------------------------------------------------------
    # 🛡️ 核心学术防线：严谨的文件级物理隔离 (File-based Split)
    # ---------------------------------------------------------
    train_indices = []
    val_indices = []
    
    for idx, (path, _) in enumerate(full_dataset.samples):
        # 训练集：只包含 1号样本生成的所有图片
        if '-1_slice' in path:
            train_indices.append(idx)
        # 验证集：只包含 2号样本生成的所有图片
        elif '-2_slice' in path:
            val_indices.append(idx)
            
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    print(f"📊 物理隔离完成！训练集(-1文件): {len(train_dataset)}张 | 盲测集(-2文件): {len(val_dataset)}张")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    # 测试集不需要打乱
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("\n⏳ 正在加载预训练的 ResNet-18 模型...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print("\n🚀 开始严谨模式训练...\n" + "="*50)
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
              f"Train Acc: {train_acc:.2f}% | Val Acc (Blind Test): {val_acc:.2f}%")

    print("="*50)
    print("🎉 严谨训练闭环完成！")
    
    # 训练结束后，调用画图函数
    evaluate_and_plot_confusion_matrix(model, val_loader, class_names, device)

if __name__ == '__main__':
    main()