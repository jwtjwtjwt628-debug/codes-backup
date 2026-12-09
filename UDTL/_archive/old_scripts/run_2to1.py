import os
import time

# 包含全部 12 种 2-to-1 组合
tasks_2to1 = [
    # 源域包含 0
    '"[[0,1],[2]]"', '"[[0,1],[3]]"', 
    '"[[0,2],[1]]"', '"[[0,2],[3]]"',
    '"[[0,3],[1]]"', '"[[0,3],[2]]"',
    # 源域包含 1, 2, 3
    '"[[1,2],[0]]"', '"[[1,2],[3]]"',
    '"[[1,3],[0]]"', '"[[1,3],[2]]"',
    '"[[2,3],[0]]"', '"[[2,3],[1]]"'
]

print("\n" + "🔥"*30)
print("启动补充实验：2 源域 -> 1 目标域 (不完整源域泛化)")
print(f"总计包含 {len(tasks_2to1)} 个任务，多源对抗机制 (AdversarialNet) 将全程开启！")
print("🔥"*30 + "\n")

for task_str in tasks_2to1:
    print(f"\n=======================================================")
    print(f"🚀 正在执行任务: {task_str}")
    
    cmd = (
        f"python train_advanced.py "
        f"--method DG "
        f"--data_name multi_CWRU "
        f"--data_dir ./CWRU "
        f"--transfer_task {task_str} "
        f"--domain_adversarial True "  # 2个源域，对抗机制稳稳开启
        f"--adversarial_loss DA "
        f"--max_epoch 300 "
        f"--batch_size 32"
    )
    
    os.system(cmd)
    time.sleep(2)  # 给显存一点释放时间

print("\n🎉 2-to-1 所有补充任务运行完毕！")