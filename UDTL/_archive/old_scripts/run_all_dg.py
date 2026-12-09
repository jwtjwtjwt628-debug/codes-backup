import os
import time

# 剩下的三个留一法泛化盲测任务
tasks = [
    '"[[1,2,3],[0]]"',  # 挑战 0 HP
    '"[[0,2,3],[1]]"',  # 挑战 1 HP
    '"[[0,1,3],[2]]"'   # 挑战 2 HP
]

print("\n" + "="*60)
print("🚀 开始批量运行剩下的 Domain Generalization 泛化任务")
print("="*60 + "\n")

for task in tasks:
    print(f"\n---> 正在运行盲测任务: 源域融合 -> 目标域 {task}")
    
    cmd = (
        f"python train_advanced.py "
        f"--method DG "
        f"--data_name multi_CWRU "
        f"--data_dir ./CWRU "
        f"--transfer_task {task} "
        f"--domain_adversarial True "
        f"--adversarial_loss DA "
        f"--max_epoch 300 "
        f"--batch_size 32"
    )
    
    os.system(cmd)
    time.sleep(2)  # 给系统一点缓冲时间

print("\n🎉 所有泛化挑战任务全部运行完毕！")