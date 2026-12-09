import os
import glob
import re
import pandas as pd

# 我们依然保留这个字典，用于给结果贴上“学术定性”标签
task_meanings = {
    "[[1, 2], [0, 3]]": "双向外推 (舒适区 -> 极限两端)",
    "[[0, 3], [1, 2]]": "双向内插 (极限两端 -> 舒适区)",
    "[[0, 1], [2, 3]]": "长距重载外推 (全轻载 -> 全重载)",
    "[[2, 3], [0, 1]]": "长距轻载外推 (全重载 -> 全轻载)",
    "[[0, 2], [1, 3]]": "交错跳跃泛化 (跨越式离散特征)",
    "[[1, 3], [0, 2]]": "交错跳跃泛化 (跨越式离散特征)"
}

def extract_level2_results():
    print("🔍 正在通过规范文件夹名称解析 Level 2 实验结果...\n")
    
    log_files = glob.glob('./checkpoint/DG/*/*/train.log')
    results = []

    for log_file in log_files:
        # 获取我们刚修好的、极其规范的文件夹名字 (例如: s_1_2_t_0_3)
        folder_name = log_file.split(os.sep)[-3]
        
        # 安全防御：如果不是包含 _t_ 的标准文件夹，直接跳过
        if '_t_' not in folder_name:
            continue
            
        # === 核心逻辑：从文件夹名反推任务名 ===
        # 将 s_1_2_t_0_3 切割成 ['s_1_2', '0_3']
        parts = folder_name.split('_t_')
        src_part = parts[0].replace('s_', '')  # 得到 "1_2"
        tgt_part = parts[1]                    # 得到 "0_3"
        
        src_list = src_part.split('_')  # 变成 ['1', '2']
        tgt_list = tgt_part.split('_')  # 变成 ['0', '3']
        
        # 完美重构为字典的 Key 格式: "[[1, 2], [0, 3]]"
        clean_task_str = f"[[{', '.join(src_list)}], [{', '.join(tgt_list)}]]"

        # 如果这个任务不在我们定义的 Level 2 字典里，说明可能是别的级别的任务，跳过
        if clean_task_str not in task_meanings:
            continue

        # 读取日志内容抓取准确率
        with open(log_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        best_acc = None
        for line in reversed(lines):
            if "save best model" in line:
                acc_match = re.search(r'acc\s+([0-9.]+)', line)
                if acc_match:
                    best_acc = float(acc_match.group(1)) * 100
                break
                
        if best_acc is not None:
            # 避免重复读取
            if not any(r['任务组合'] == clean_task_str for r in results):
                results.append({
                    "任务组合": clean_task_str,
                    "学术物理意义": task_meanings[clean_task_str],
                    "零样本准确率": f"{best_acc:.2f}%",
                    "_pure_acc": best_acc
                })

    if not results:
        print("⚠️ 未找到有效日志，请确认是否已经使用修改后的底层代码跑出了新文件夹。")
        return

    df = pd.DataFrame(results)
    # 按准确率从高到低排序
    df = df.sort_values(by="_pure_acc", ascending=False)
    avg_acc = df["_pure_acc"].mean()
    df = df.drop(columns=["_pure_acc"])
    
    print("="*85)
    print("🏆 Level 2：双源域双盲测 (Dual-Source to Dual-Target) 挑战结果")
    print("="*85)
    print(df.to_string(index=False))
    print("-" * 85)
    print(f"🌟 Level 2 平均盲测准确率: {avg_acc:.2f}%")
    print("="*85)

if __name__ == "__main__":
    extract_level2_results()