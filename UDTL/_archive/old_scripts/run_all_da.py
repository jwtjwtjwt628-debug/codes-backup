import os
import time

# 完整的 4 个留一法多源域自适应任务
tasks = [
    '"[[1,2,3],[0]]"',  # 适配 0 HP
    '"[[0,2,3],[1]]"',  # 适配 1 HP
    '"[[0,1,3],[2]]"',  # 适配 2 HP
    '"[[0,1,2],[3]]"'   # 适配 3 HP
]

print("\n" + "="*65)
print("🚀 开始批量运行 Multi-Source Domain Adaptation (多源域自适应)")
print("   -> 特点：目标域无标签数据将参与训练对齐")
print("="*65 + "\n")

for task in tasks:
    print(f"\n---> 正在运行 DA 适配任务: 源域 -> 目标域 {task}")
    
    # 注意：这里的 --method 改成了 DA
    cmd = (
        f"python train_advanced.py "
        f"--method DA "                       
        f"--data_name multi_CWRU "
        f"--data_dir ./CWRU "
        f"--transfer_task {task} "
        f"--domain_adversarial True "
        f"--adversarial_loss DA "
        f"--max_epoch 300 "
        f"--batch_size 32"
    )
    
    os.system(cmd)
    time.sleep(2)  

print("\n🎉 所有 Multi-DA 适配任务全部运行完毕！")