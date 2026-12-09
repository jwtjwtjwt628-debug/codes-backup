import os

print("\n" + "="*65)
print("🌟 开始运行终极挑战：领域泛化 (Domain Generalization, DG) 🌟")
print("   -> 训练集：0HP, 1HP, 2HP (完全融合)")
print("   -> 测试集：3HP (对模型完全未知)")
print("="*65 + "\n")

# 核心任务配置：源域为0,1,2，目标域为3
task = '"[[0],[1,2,3]]"' 

cmd = (
    f"python train_advanced.py "
    f"--method DG "                       # 核心修改 1：启用 DG 模式
    f"--data_name multi_CWRU "            
    f"--data_dir ./CWRU "           
    f"--transfer_task {task} "            # 核心修改 2：多源单目标
    f"--domain_adversarial True "         # 开启多域联合对抗
    f"--adversarial_loss DA "             # 使用基础对抗损失
    f"--max_epoch 300 "
    f"--batch_size 32"
)

print(f"执行命令: {cmd}\n")
os.system(cmd)

print("\n🎉 DG 任务运行完毕！")