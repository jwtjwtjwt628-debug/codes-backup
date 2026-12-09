import os
import glob
import re
import pandas as pd

# 给 SSDG 任务贴上学术标签
task_meanings = {
    "[[0], [1, 2, 3]]": "单源向外泛化 (空载 -> 全重载)",
    "[[1], [0, 2, 3]]": "单源居中泛化 (轻载 -> 其余)",
    "[[2], [0, 1, 3]]": "单源居中泛化 (中载 -> 其余)",
    "[[3], [0, 1, 2]]": "单源向内泛化 (满载 -> 全轻载)"
}

def extract_ssdg_results():
    print("🔍 正在扫描 Level 3 (单源域) 实验结果...\n")
    
    log_files = glob.glob('./checkpoint/DG/*/*/train.log')
    log_files.sort(key=os.path.getmtime, reverse=True)
    results = []

    for log_file in log_files:
        folder_name = log_file.split(os.sep)[-3]
        
        if '_t_' not in folder_name:
            continue
            
        try:
            parts = folder_name.split('_t_')
            src_part = parts[0].replace('s_', '') # 得到 "0"
            tgt_part = parts[1]                   # 得到 "1_2_3"
            
            src_list = src_part.split('_')
            tgt_list = tgt_part.split('_')
            
            # 只有源域数量为 1 的才属于 Level 3
            if len(src_list) != 1:
                continue
                
            clean_task_str = f"[[{', '.join(src_list)}], [{', '.join(tgt_list)}]]"
        except:
            continue

        if clean_task_str not in task_meanings:
            continue

        with open(log_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        best_acc = None
        for line in reversed(lines):
            if "save best model" in line:
                acc_match = re.search(r'acc\s+([0-9.]+)', line)
                if match := acc_match:
                    best_acc = float(match.group(1)) * 100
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
        print("⚠️ 未找到有效日志，请确认是否已运行 run_ssdg.py。")
        return

    df = pd.DataFrame(results)
    df = df.sort_values(by="任务组合")
    avg_acc = df["_pure_acc"].mean()
    df = df.drop(columns=["_pure_acc"])
    
    print("="*85)
    print("🏆 Level 3：单源域泛化 (Single-Source Domain Generalization) 结果")
    print("="*85)
    print(df.to_string(index=False))
    print("-" * 85)
    print(f"🌟 SSDG 平均准确率 (模型性能底线): {avg_acc:.2f}%")
    print("="*85)

if __name__ == "__main__":
    extract_ssdg_results()