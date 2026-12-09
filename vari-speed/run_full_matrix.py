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

# 解决 Matplotlib 中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# ================= 配置参数 =================
DATA_DIR = './dataset_image'    
BATCH_SIZE = 32                 
EPOCHS = 10                     
LR = 0.0001 
CONDITIONS = ['A', 'B', 'C', 'D'] # 渥太华数据集的 4 种工况
# ============================================

def evaluate_and_plot(model, val_loader, class_names, device, src, tgt, val_acc):
    """单独的画图函数，动态命名并保存"""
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
    # 同工况用蓝色，跨工况用红色，视觉上直观区分！
    cmap_color = "Blues" if src == tgt else "Reds"
    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap=cmap_color, 
                xticklabels=class_names, yticklabels=class_names)
    
    title_type = "同工况物理隔离" if src == tgt else "跨工况域偏移"
    plt.title(f'[{title_type}] {src} -> {tgt} 混淆矩阵 (Acc: {val_acc:.2f}%)', fontsize=16)
    plt.ylabel('真实标签 (True Label)', fontsize=14)
    plt.xlabel('预测标签 (Predicted Label)', fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    save_name = f'cm_{src}_to_{tgt}.png'
    plt.savefig(save_name, dpi=300)
    plt.close() # 关闭画板，防止内存溢出
    print(f"✅ 混淆矩阵已保存为 '{save_name}'")

def train_and_evaluate_pair(src, tgt, full_dataset, class_names, device):
    """执行单组 (Source -> Target) 的训练和测试"""
    print(f"\n" + "="*60)
    print(f"🚀 开始任务: 源工况 [{src}]  --->  目标工况 [{tgt}]")
    print("="*60)

    train_indices = []
    val_indices = []
    
    # --- 🛡️ 动态物理隔离路由逻辑 ---
    for idx, (path, _) in enumerate(full_dataset.samples):
        filename = os.path.basename(path) # 提取文件名
        
        if src == tgt:
            # 【同工况】：Train (1, 2), Test (3)
            if f"-{src}-1" in filename or f"-{src}-2" in filename:
                train_indices.append(idx)
            elif f"-{src}-3" in filename:
                val_indices.append(idx)
        else:
            # 【跨工况】：Train (全部源域), Test (全部目标域)
            if f"-{src}-" in filename:
                train_indices.append(idx)
            elif f"-{tgt}-" in filename:
                val_indices.append(idx)

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    
    print(f"📊 数据划分: 训练集 {len(train_dataset)} 张 | 测试集 {len(val_dataset)} 张")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 🚨 致命细节：每次必须重新初始化模型，清空上一个任务的权重！
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # 训练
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

        # 验证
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
    print(f"🔥 全矩阵盲测启动！计算设备: {device}\n")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("⏳ 正在加载并索引全量数据集 (可能需要几十秒)...")
    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = full_dataset.classes
    print(f"📁 发现类别: {class_names} | 总图片数: {len(full_dataset)}\n")

    # 存储最终结果的矩阵
    results_matrix = pd.DataFrame(index=CONDITIONS, columns=CONDITIONS)

    # ============================================
    # 🌟 双重 for 循环：遍历全矩阵 (16个任务)
    # ============================================
    total_tasks = len(CONDITIONS) * len(CONDITIONS)
    current_task = 1
    
    for src in CONDITIONS:
        for tgt in CONDITIONS:
            print(f"\n进度: [{current_task}/{total_tasks}]")
            # 核心执行函数
            final_acc = train_and_evaluate_pair(src, tgt, full_dataset, class_names, device)
            # 将结果写入矩阵
            results_matrix.loc[src, tgt] = f"{final_acc:.2f}%"
            current_task += 1

    # ============================================
    # 🏆 打印最终的全矩阵实验结果表
    # ============================================
    print("\n" + "*"*60)
    print("🏆 纯 CNN (ResNet-18) 变工况全矩阵盲测结果汇总")
    print("*"*60)
    print("【行】代表 Source (训练域)  |  【列】代表 Target (测试域)")
    print(results_matrix.to_markdown())
    print("*"*60)
    
    # 顺手存一个 CSV 方便后续写论文直接用 Excel 绘图
    results_matrix.to_csv("CNN_Full_Matrix_Results.csv")
    print("📁 表格已保存为 'CNN_Full_Matrix_Results.csv'")

if __name__ == '__main__':
    main()