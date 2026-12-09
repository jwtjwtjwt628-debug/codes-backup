import os
import glob
import re
import pandas as pd

# 给 12 种组合贴上极其专业的学术分析标签
task_meanings = {
    "[[0, 1], [2]]": "连续轻载外推 (源:极轻/轻 -> 测:中)",
    "[[0, 1], [3]]": "长距轻载外推 (源:极轻/轻 -> 测:极重)",
    "[[0, 2], [1]]": "离散特征内插 (源:极轻/中 -> 测:轻)",
    "[[0, 2], [3]]": "离散特征外推 (源:极轻/中 -> 测:极重)",
    "[[0, 3], [1]]": "极距包络内插 (源:极轻/极重 -> 测:轻)",
    "[[0, 3], [2]]": "极距包络内插 (源:极轻/极重 -> 测:中)",
    "[[1, 2], [0]]": "连续中载外推 (源:轻/中 -> 测:极轻)",
    "[[1, 2], [3]]": "连续中载外推 (源:轻/中 -> 测:极重)",
    "[[1, 3], [0]]": "长距重载外推 (源:轻/极重 -> 测:极轻)",
    "[[1, 3], [2]]": "离散特征内插 (源:轻/极重 -> 测:中)",
    "[[2, 3], [0]]": "长距重载下推 (源:中/极重 -> 测:极轻)",
    "[[2, 3], [1]]": "连续重载下推 (源:中/极重 -> 测:轻)"
}

def extract_2to1_results():
    print("🔍 正在通过规范文件夹解析 2-to-1 (双源单测) 实验结果...\n")
    
    log_files = glob.glob('./checkpoint/DG/*/*/train.log')
    results = []

    for log_file in log_files:
        folder_name = log_file.split(os.sep)[-3]
        
        # 安全防御：只处理标准格式的文件夹
        if '_t_' not in folder_name:
            continue
            
        # === 反向解析逻辑 ===
        # 例如将 s_1_2_t_0 切割成 ['s_1_2', '0']
        try:
            parts = folder_name.split('_t_')
            src_part = parts[0].replace('s_', '')  # 得到 "1_2"
            tgt_part = parts[1]                    # 得到 "0"
            
            src_list = src_part.split('_')  # 变成 ['1', '2']
            tgt_list = tgt_part.split('_')  # 变成 ['0']
            
            # 重构任务字符串: "[[1, 2], [0]]"
            clean_task_str = f"[[{', '.join(src_list)}], [{', '.join(tgt_list)}]]"
        except Exception as e:
            continue

        if clean_task_str not in task_meanings:
            continue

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
            if not any(r['任务组合'] == clean_task_str for r in results):
                results.append({
                    "任务组合": clean_task_str,
                    "学术物理意义": task_meanings[clean_task_str],
                    "盲测准确率": f"{best_acc:.2f}%",
                    "_pure_acc": best_acc
                })

    if not results:
        print("⚠️ 未找到有效日志。")
        return

    df = pd.DataFrame(results)
    # 按照任务组排序，方便观察规律
    df = df.sort_values(by="任务组合")
    avg_acc = df["_pure_acc"].mean()
    df = df.drop(columns=["_pure_acc"])
    
    print("="*85)
    print("🏆 补充实验：不完整源域 (2 源 -> 1 测) 零样本泛化结果")
    print("="*85)
    print(df.to_string(index=False))
    print("-" * 85)
    print(f"🌟 2-to-1 平均泛化准确率: {avg_acc:.2f}%")
    print("="*85)

if __name__ == "__main__":
    extract_2to1_results()