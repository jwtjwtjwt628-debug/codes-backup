import os
import glob
import re
import pandas as pd

def extract_dg_results():
    print("🔍 正在扫描 Domain Generalization (DG) 实验日志...\n")
    
    # 精准定位 DG 文件夹下的所有日志
    log_files = glob.glob('./checkpoint/DG/*/*/train.log')
    if not log_files:
        print("❌ 未找到任何 DG 日志文件，请检查目录！")
        return

    results = []

    for log_file in log_files:
        with open(log_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 巧妙地从原作者创建的文件夹名字里提取任务信息
        # 比如路径长这样: ./checkpoint/DG\s_0_1_2_t3\...\train.log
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
        
        # 倒序扫描，抓取最后一个 best model 记录
        for line in reversed(lines):
            if "save best model" in line:
                match = re.search(r'acc\s+([0-9.]+)', line)
                if match:
                    best_acc = float(match.group(1)) * 100
                break
                
        if best_acc is not None:
            results.append({
                "泛化盲测任务 (LODO)": task_name,
                "未知目标工况 (HP)": tgt_part,
                "零样本诊断准确率": f"{best_acc:.2f}%",
                "纯数值": best_acc
            })

    if not results:
        print("⚠️ 日志扫描完毕，但未发现有效准确率，可能还没跑完。")
        return

    # 转化为 DataFrame，按目标域排序，并计算平均值
    df = pd.DataFrame(results)
    df = df.sort_values(by="未知目标工况 (HP)")
    avg_acc = df["纯数值"].mean()
    df = df.drop(columns=["纯数值"])
    
    print("="*65)
    print("🏆 领域泛化 (Domain Generalization) 零样本盲测结果表")
    print("="*65)
    print(df.to_string(index=False))
    print("-" * 65)
    print(f"🌟 LODO 平均泛化准确率: {avg_acc:.2f}%")
    print("="*65)
    
    csv_name = "DG_ZeroShot_Results_Final.csv"
    df.to_csv(csv_name, index=False, encoding='utf-8-sig')
    print(f"\n✅ 最新表格已保存至: {csv_name}")

if __name__ == "__main__":
    extract_dg_results()