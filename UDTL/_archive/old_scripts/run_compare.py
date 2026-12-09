import os
import time
import subprocess
import re
import csv
from datetime import datetime
import sys

# ==============================================================================
# 🎯 核心参数配置区
# ==============================================================================
MAX_EPOCH = 100 

target_tasks = [
    '"[[3],[0]]"',        
    '"[[3],[0,1,2]]"'     
]

base_cmd = (
    "python train_advanced.py "
    "--data_name multi_CWRU "
    "--data_dir ./CWRU "
    f"--max_epoch {MAX_EPOCH} "
    "--batch_size 32 "
)

csv_filename = f"Chapter4_Results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"

with open(csv_filename, mode='w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(["实验类型", "迁移任务", "算法模型", "最佳准确率 (%)"])

print(f"📊 实验结果将实时自动保存至: {csv_filename}")

# ==============================================================================
# 1️⃣ 实验一：核心发散迁移实验矩阵
# ==============================================================================
baselines = {
    "1_Source_Only_ERM": "--method DG",
    "2_MMD_Transfer": "--method DA --distance_metric True --distance_loss MK-MMD",
    "3_DANN_Global": "--method DA --domain_adversarial True --adversarial_loss DA",
    "4_CDANN_Standard": "--method DA --domain_adversarial True --adversarial_loss CDA",
    "5_CDANN_FG_Ours": "--method DA --domain_adversarial True --adversarial_loss CDANN-FG" 
}

print("\n" + "🔥"*30)
print(f"启动第四章：核心对比实验矩阵 (Max Epoch = {MAX_EPOCH})")
print("🔥"*30 + "\n")

for task in target_tasks:
    for method_name, method_args in baselines.items():
        print(f"\n=======================================================")
        print(f"🚀 [对比实验] 当前任务: {task} | 当前方法: {method_name}")
        
        cmd = f"{base_cmd} --transfer_task {task} {method_args}"
        print(f"执行命令: {cmd}\n")
        
        # 🌟 核心升级：实时流式读取，完美支持 tqdm 进度条
        process = subprocess.Popen(
            cmd, 
            shell=True, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT, 
            text=True
        )
        
        output = ""
        # 逐字符读取，保证进度条的 \r 刷新效果能立刻显示在屏幕上
        while True:
            char = process.stdout.read(1)
            if not char and process.poll() is not None:
                break
            sys.stdout.write(char) # 打印到屏幕
            sys.stdout.flush()     # 强制刷新缓冲区
            output += char         # 收集到字符串中用于后期正则匹配
        
        # 匹配最后一次打印的最佳准确率
        accuracies = re.findall(r'acc\s*(\d+\.\d+)', output)
        
        print("\n" + "-"*40)
        if accuracies:
            best_acc = round(float(accuracies[-1]) * 100, 2)
            print(f"✅ 提取成功! {method_name} 的最高准确率: {best_acc}%")
        else:
            best_acc = "Error"
            print(f"❌ 警告: 未提取到准确率！")

        # 写入 CSV
        with open(csv_filename, mode='a', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(["核心对比", task, method_name, best_acc])
            
        time.sleep(2) 

print(f"\n🎉🎉🎉 所有实验运行完毕！结果已保存至 [{csv_filename}]")