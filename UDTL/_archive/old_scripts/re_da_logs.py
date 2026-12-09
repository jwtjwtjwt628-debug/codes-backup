import os
import glob
import re
import pandas as pd

def extract_da_results():
    print("🔍 正在扫描 Multi-Domain Adaptation (DA) 实验日志...\n")
    
    # 注意：这里扫描的是 DA 文件夹
    log_files = glob.glob('./checkpoint/DA/*/*/train.log')
    if not log_files:
        print("❌ 未找到任何 DA 日志文件，请检查目录！")
        return

    results = []

    for log_file in log_files:
        with open(log_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        folder_name = log_file.split(os.sep)[-3] 
        
        if "_t" in folder_name:
            src_part, tgt_part = folder_name.split("_t")
            src_domains = src_part.replace("s_", "").split("_")
            src_str = f"[{','.join(src_domains)}]"
            tgt_str = f"[{tgt_part}]"
            task_name = f"{src_str} -> {tgt_str}"
        else:
            task_name = folder_name
            tgt_part = "未知"

        best_acc = None
        
        for line in reversed(lines):
            if "save best model" in line:
                match = re.search(r'acc\s+([0-9.]+)', line)
                if match:
                    best_acc = float(match.group(1)) * 100
                break
                
        if best_acc is not None:
            results.append({
                "多源自适应任务 (Multi-DA)": task_name,
                "目标工况 (HP)": tgt_part,
                "适配诊断准确率": f"{best_acc:.2f}%",
                "纯数值": best_acc
            })

    if not results:
        print("⚠️ 日志扫描完毕，但未发现有效准确率。")
        return

    df = pd.DataFrame(results)
    df = df.sort_values(by="目标工况 (HP)")
    avg_acc = df["纯数值"].mean()
    df = df.drop(columns=["纯数值"])
    
    print("="*65)
    print("🏆 多源域自适应 (Multi-DA) 结果表")
    print("="*65)
    print(df.to_string(index=False))
    print("-" * 65)
    print(f"🌟 Multi-DA 平均准确率: {avg_acc:.2f}%")
    print("="*65)
    
    csv_name = "DA_Results_Final.csv"
    df.to_csv(csv_name, index=False, encoding='utf-8-sig')
    print(f"\n✅ DA 表格已保存至: {csv_name}")

if __name__ == "__main__":
    extract_da_results()