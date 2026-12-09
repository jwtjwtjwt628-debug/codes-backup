#!/bin/bash
# 持久化运行剩余实验：噪声鲁棒性(σ=1.0,2.0) + 标注比例敏感性
# 用法: tmux new -d -s experiments 'bash run_all_remaining.sh'
set -e
cd /home/jingwanting/codes/IEFG-CDAN
LOG=results/experiments_$(date +%Y%m%d_%H%M).log

echo "========================================" | tee -a $LOG
echo "开始: $(date)" | tee -a $LOG
echo "========================================" | tee -a $LOG

# --- 1. 噪声鲁棒性 (剩余 σ=1.0, 2.0) ---
echo "[1/2] 噪声鲁棒性 σ=1.0 2.0 ..." | tee -a $LOG
conda run -n iefg python run_noise_robustness.py --sigmas 1.0 2.0 2>&1 | tee -a $LOG

# 合并到已有 CSV
EXISTING_CSV=$(ls -t results/noise_robustness_20261030_1305.csv 2>/dev/null | head -1)
NEW_CSV=$(ls -t results/noise_robustness_*.csv | grep -v 1305 | head -1)
if [ -n "$EXISTING_CSV" ] && [ -n "$NEW_CSV" ]; then
    tail -n +2 "$NEW_CSV" >> "$EXISTING_CSV"
    echo "已合并到 $EXISTING_CSV" | tee -a $LOG
fi

# 清理 checkpoint
rm -rf checkpoint/ 2>/dev/null

# --- 2. 标注比例敏感性 ---
echo "[2/2] 标注比例敏感性 ..." | tee -a $LOG
conda run -n iefg python run_ratio_sensitivity.py 2>&1 | tee -a $LOG

# 清理 checkpoint
rm -rf checkpoint/ 2>/dev/null

echo "========================================" | tee -a $LOG
echo "全部完成: $(date)" | tee -a $LOG
echo "========================================" | tee -a $LOG
