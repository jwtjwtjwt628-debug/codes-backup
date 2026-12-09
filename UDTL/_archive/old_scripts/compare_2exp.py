import os
import time
import subprocess
import re
import csv
from datetime import datetime
import sys

# ==============================================================================
# 🎯 第四章核心实验矩阵自动化脚本 (究极无敌版)
# ==============================================================================

# 统一控制 Epoch 数量 (100个epoch足够验证模型收敛情况)
MAX_EPOCH = 50 

# 选取第四章最核心的两个跨负载工况迁移任务
target_tasks = [
    '"[[3],[0]]"',        # 单对单 (远距离长跨度外推)
    '"[[3],[0,1,2]]"'     # 单对多 (极易发生类别混叠的极端发散任务)
]

# 通用基础命令
base_cmd = (
    "python train_advanced.py "
    "--data_name multi_CWRU "
    "--data_dir ./CWRU "
    f"--max_epoch {MAX_EPOCH} "
    "--batch_size 32 "
)

# 自动生成带有时间戳的测试结果文件
csv_filename = f"Chapter4_Results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"

# 初始化 CSV 文件并写入表头
with open(csv_filename, mode='w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(["实验类型", "迁移任务", "算法模型 / 判别器设置", "最佳准确率 (%)"])

print(f"📊 实验开始！所有结果将实时安全追加至: [{csv_filename}]")

# ==============================================================================
# 1️⃣ 实验一：主流迁移诊断算法对比实验
# ==============================================================================
baselines = {
    "1_Source_Only_ERM": "--method DG", 
    "2_MMD_Transfer": "--method DA --distance_metric True --distance_loss MK-MMD",
    "3_DANN_Global": "--method DA --domain_adversarial True --adversarial_loss DA",
    "4_CDANN_Standard": "--method DA --domain_adversarial True --adversarial_loss CDA",
    "5_CDANN_FG_Ours": "--method DA --domain_adversarial True --adversarial_loss CDANN-FG" 
}

print("\n" + "🔥"*30)
print(f"启动实验一：核心对比实验矩阵 (Max Epoch = {MAX_EPOCH})")
print("🔥"*30 + "\n")

for task in target_tasks:
    for method_name, method_args in baselines.items():
        print(f"\n=======================================================")
        print(f"🚀 [核心对比] 当前任务: {task} | 当前方法: {method_name}")
        
        cmd = f"{base_cmd} --transfer_task {task} {method_args}"
        print(f"执行命令: {cmd}\n")
        
        # 实时流式读取，支持 tqdm 进度条显示
        process = subprocess.Popen(
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        
        output = ""
        while True:
            char = process.stdout.read(1)
            if not char and process.poll() is not None:
                break
            sys.stdout.write(char) 
            sys.stdout.flush()     
            output += char         
        
        # 🌟 终极匹配方案：抓取每一个 epoch 的验证集准确率
        accuracies = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', output)
        
        print("\n" + "-"*45)
        if accuracies:
            # 将所有抓到的准确率转换为浮点数，并提取最大值
            best_acc_float = max([float(a) for a in accuracies])
            best_acc = round(best_acc_float * 100, 2)
            print(f"✅ 完美捕获! {method_name} 的最高准确率: {best_acc}%")
        else:
            best_acc = "Error"
            print(f"❌ 警告: 训练失败或日志异常，未能提取到准确率！")

        # 将最高成绩实时写入 CSV
        with open(csv_filename, mode='a', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(["核心对比实验", task, method_name, best_acc])
            
        time.sleep(3) # 让显卡喘口气，释放显存

# ==============================================================================
# 2️⃣ 实验二：判别器粒度消融实验 (证明你的 K=10 是最优解)
# ==============================================================================
k_values = [1, 5, 10]

print("\n" + "🧪"*30)
print("启动实验二：判别器细粒度消融实验")
print("控制变量：验证全局(K=1)、分组(K=5)与类别级(K=10)的影响")
print("🧪"*30 + "\n")

# 消融实验固定采用最难的发散任务
ablation_task = '"[[3],[0,1,2]]"'

for k in k_values:
    print(f"\n=======================================================")
    print(f"🔬 [消融实验] 目标任务: {ablation_task} | 判别器数量 K = {k}")
    
    cmd = (f"{base_cmd} --transfer_task {ablation_task} "
           f"--method DA --domain_adversarial True --adversarial_loss CDANN-FG "
           f"--num_discriminators {k}")
    print(f"执行命令: {cmd}\n")
    
    process = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    
    output = ""
    while True:
        char = process.stdout.read(1)
        if not char and process.poll() is not None:
            break
        sys.stdout.write(char) 
        sys.stdout.flush()     
        output += char         
    
    accuracies = re.findall(r'target_val-Acc:\s*(\d+\.\d+)', output)
    
    print("\n" + "-"*45)
    if accuracies:
        best_acc_float = max([float(a) for a in accuracies])
        best_acc = round(best_acc_float * 100, 2)
        print(f"✅ 完美捕获! K={k} 时的最高准确率: {best_acc}%")
    else:
        best_acc = "Error"
        print(f"❌ 警告: 未能提取到准确率！")

    with open(csv_filename, mode='a', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(["判别器消融实验", ablation_task, f"CDANN-FG (K={k})", best_acc])
        
    time.sleep(3)

print("\n" + "🎉"*20)
print(f"所有对比与消融实验已全部圆满结束！")
print(f"请在工程目录下双击打开 [{csv_filename}] 查看最终华丽的战绩！")
print("🎉"*20)