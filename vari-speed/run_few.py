import os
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
import pandas as pd
import random

# 解决 Matplotlib 中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    
BATCH_SIZE = 32                 
EPOCHS = 10                     
LR = 0.0001 
CONDITIONS = ['A', 'B', 'C', 'D']

# 🚨 核心难度旋钮：极端小样本设定
SAMPLES_PER_CLASS = 50  # 👈 每种故障类别只给 50 张图！总训练集被强行压缩到 250 张。
# ============================================

def evaluate_and_plot(model, val_loader, class_names, device, src, tgt, val_acc):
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
    cmap_color = "Blues" if src == tgt else "Reds"
    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap=cmap_color, 
                xticklabels=class_names, yticklabels=class_names)
    
    # 标题注明是“小样本”
    title_type = "同工况 (小样本测试)" if src == tgt else "跨工况+小样本 极端泛化"
    plt.title(f'[{title_type}] {src} -> {tgt} (Acc: {val_acc:.2f}%)', fontsize=16)
    plt.ylabel('真实标签 (True Label)', fontsize=14)
    plt.xlabel('预测标签 (Predicted Label)', fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    save_name = f'cm_fewshot_{src}_to_{tgt}.png'
    plt.savefig(save_name, dpi=300)
    plt.close()
    print(f"✅ 混淆矩阵已保存为 '{save_name}'")

def train_and_evaluate_pair(src, tgt, dataset_full, class_names, device):
    print(f"\n" + "="*60)
    print(f"🚀 极限数据饥饿挑战: 源工况[{src}] ---> 目标工况[{tgt}]")
    print("="*60)

    raw_train_indices = []
    val_indices = []
    
    # 1. 物理隔离与动态路由逻辑 (找出所有符合条件的索引)
    for idx, (path, _) in enumerate(dataset_full.samples):
        filename = os.path.basename(path)
        
        if src == tgt:
            # 同工况：1,2号试次做训练池，3号试次做测试
            if f"-{src}-1" in filename or f"-{src}-2" in filename:
                raw_train_indices.append(idx)
            elif f"-{src}-3" in filename:
                val_indices.append(idx)
        else:
            # 跨工况：源工况全量做训练池，目标工况全量做测试
            if f"-{src}-" in filename:
                raw_train_indices.append(idx)
            elif f"-{tgt}-" in filename:
                val_indices.append(idx)

    # =====================================================================
    # 🚨 偷天换日：强行执行小样本截断 (Few-Shot Subsampling)
    # =====================================================================
    class_indices_dict = {i: [] for i in range(len(class_names))}
    
    # 把训练池里的所有索引，按真实的故障类别分好
    for idx in raw_train_indices:
        _, label = dataset_full.samples[idx]
        class_indices_dict[label].append(idx)
    
    train_indices = []
    # 从每个类别的海量数据中，只“抠”出极少数的 50 张！
    for label, indices in class_indices_dict.items():
        sample_num = min(SAMPLES_PER_CLASS, len(indices))
        # 设定随机种子可保证每次抽的这50张是一样的，方便后续公平对比 (如果需要可去掉seed)
        random.seed(42) 
        train_indices.extend(random.sample(indices, sample_num))
    # =====================================================================

    train_dataset = Subset(dataset_full, train_indices)
    val_dataset = Subset(dataset_full, val_indices)
    
    print(f"📊 极端小样本截断: 训练集骤降至 {len(train_dataset)} 张 | 测试集(全量) {len(val_dataset)} 张")

    # 注意这里因为数据极少，每个 Epoch 瞬间就能跑完
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 每次必须重新初始化模型，清空上一次的权重
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        start_time = time.time()
        
        model.train()
        running_loss = 0.0
        correct_train, total_train = 0, 0
        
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

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        val_acc = 100 * correct_val / total_val
        epoch_time = time.time() - start_time
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
        print(f"Epoch [{epoch+1:02d}/{EPOCHS:02d}] | Time: {epoch_time:.1f}s | "
              f"Loss: {running_loss/len(train_loader):.4f} | "
              f"Train: {train_acc:.2f}% | Val: {val_acc:.2f}%")

    # 跑完 Epoch 后画图并返回最佳准确率
    evaluate_and_plot(model, val_loader, class_names, device, src, tgt, best_val_acc)
    return best_val_acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Few-Shot 极端小样本全矩阵盲测启动！计算设备: {device}\n")

    # 恢复极其纯净的原始环境，不加任何人为物理噪声
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("⏳ 正在加载全局数据集...")
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes
    print(f"📁 发现类别: {class_names} | 库中总图片数: {len(dataset_full)}\n")

    results_matrix = pd.DataFrame(index=CONDITIONS, columns=CONDITIONS)
    total_tasks = len(CONDITIONS) * len(CONDITIONS)
    current_task = 1
    
    for src in CONDITIONS:
        for tgt in CONDITIONS:
            print(f"\n进度: [{current_task}/{total_tasks}]")
            final_acc = train_and_evaluate_pair(src, tgt, dataset_full, class_names, device)
            results_matrix.loc[src, tgt] = f"{final_acc:.2f}%"
            current_task += 1

    print("\n" + "*"*60)
    print("🏆 纯 CNN (ResNet-18) [极端小样本(50张/类) + 变工况] 结果汇总")
    print("*"*60)
    print("【行】代表 Source (极少样本训练)  |  【列】代表 Target (全量海量盲测)")
    print(results_matrix.to_markdown())
    print("*"*60)
    
    results_matrix.to_csv("CNN_FewShot_Matrix_Results.csv")
    print("📁 表格已保存为 'CNN_FewShot_Matrix_Results.csv'")


if __name__ == '__main__':
    main()