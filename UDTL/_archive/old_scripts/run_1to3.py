import os
import time

# 全部 4 种单源域泛化组合
tasks_ssdg = [
    '"[[0],[1,2,3]]"', # 0号轻载推全场
    '"[[1],[0,2,3]]"', # 1号工况推全场
    '"[[2],[0,1,3]]"', # 2号工况推全场
    '"[[3],[0,1,2]]"'  # 3号重载推全场
]

print("\n" + "💀"*30)
print("启动 Level 3 终极单源域泛化测试 (SSDG)")
print(f"注意：由于只有 1 个源域，对抗机制将自动关闭，测试模型底线性能。")
print("💀"*30 + "\n")

for task_str in tasks_ssdg:
    print(f"\n=======================================================")
    print(f"🚀 正在执行极限单源任务: {task_str}")
    
    cmd = (
        f"python train_advanced.py "
        f"--method DG "
        f"--data_name multi_CWRU "
        f"--data_dir ./CWRU "
        f"--transfer_task {task_str} "
        f"--domain_adversarial False "  # 必须为 False！单源域无法对抗
        f"--adversarial_loss DA "
        f"--max_epoch 300 "
        f"--batch_size 32"
    )
    
    os.system(cmd)
    time.sleep(2)

print("\n🎉 Level 3 实验全部运行完毕！你的全矩阵实验已彻底闭环！")