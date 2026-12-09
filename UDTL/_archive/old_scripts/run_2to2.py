import os
import time

# 专属 Level 2 任务包：双源域 -> 双盲测 (共 6 种)
level2_tasks = [
    '"[[1,2],[0,3]]"',  # 双向外推
    '"[[0,3],[1,2]]"',  # 双向内插
    '"[[0,1],[2,3]]"',  # 向上外推
    '"[[2,3],[0,1]]"',  # 向下外推
    '"[[0,2],[1,3]]"',  # 交错泛化
    '"[[1,3],[0,2]]"'   # 交错泛化
]

print("\n" + "🔥"*30)
print("启动 Level 2 核心压力测试：双源域联合泛化")
print(f"总计包含 {len(level2_tasks)} 个高难度盲测任务...")
print("由于全部为双源域，AdversarialNet 将全程开启！")
print("🔥"*30 + "\n")

for task_str in level2_tasks:
    print(f"\n=======================================================")
    print(f"🚀 正在执行任务: {task_str}")
    
    cmd = (
        f"python train_advanced.py "
        f"--method DG "
        f"--data_name multi_CWRU "
        f"--data_dir ./CWRU "
        f"--transfer_task {task_str} "
        f"--domain_adversarial True "  # 2个源域，固定开启对抗
        f"--adversarial_loss DA "
        f"--max_epoch 300 "
        f"--batch_size 32"
    )
    
    os.system(cmd)
    time.sleep(2)  # 给显卡一点喘息时间

print("\n🎉 Level 2 所有压力测试任务运行完毕！")