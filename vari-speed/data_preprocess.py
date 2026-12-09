import os
import numpy as np
import scipy.io as sio
import pywt
import matplotlib.pyplot as plt
from tqdm import tqdm

# ================= 配置参数 =================
RAW_DATA_DIR = './raw_data'          # 原始 .mat 文件存放路径
OUTPUT_DIR = './dataset_image'       # 生成图片的保存路径

SAMPLING_RATE = 200000               # 渥太华数据集采样率 200kHz
WINDOW_SIZE = 4000                   # 每个切片的长度 (4000点 = 0.02秒)
OVERLAP = 2000                       # 滑动窗口重叠量 (重叠50%，用于数据增强)

# CWT 小波参数
WAVENAME = 'cgau8'                   # 选用复高斯小波
TOTAL_SCALES = 64                    # 尺度数，决定了图片的纵向像素(频率分辨率)，64兼顾速度和精度

# 故障类型映射字典 (根据文件首字母自动建文件夹)
CLASS_MAP = {
    'H': 'Healthy',
    'I': 'Inner_Race',
    'O': 'Outer_Race',
    'B': 'Ball',
    'C': 'Combined'
}
# ============================================

def make_dirs():
    """初始化输出文件夹"""
    for cls_name in CLASS_MAP.values():
        dir_path = os.path.join(OUTPUT_DIR, cls_name)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)

def process_file(file_path, filename):
    """处理单个 .mat 文件并生成 CWT 图像"""
    # 1. 解析标签
    class_code = filename.split('-')[0]
    if class_code not in CLASS_MAP:
        return
    class_name = CLASS_MAP[class_code]
    
    # 2. 读取数据 (渥太华数据的振动信号在 Channel_1)
    try:
        mat_data = sio.loadmat(file_path)
        vibration_signal = mat_data['Channel_1'].flatten()
    except Exception as e:
        print(f"读取文件 {filename} 失败: {e}")
        return

    # 3. 准备小波变换的尺度
    fc = pywt.central_frequency(WAVENAME)
    cparam = 2 * fc * TOTAL_SCALES
    scales = cparam / np.arange(TOTAL_SCALES, 0, -1)

    # 4. 滑动窗口切片
    total_length = len(vibration_signal)
    step = WINDOW_SIZE - OVERLAP
    
    # 计算可以切多少片
    num_slices = (total_length - WINDOW_SIZE) // step + 1
    
    # 文件名前缀，用于命名生成的图片
    base_name = filename.replace('.mat', '')

    for i in range(num_slices):
        start_idx = i * step
        end_idx = start_idx + WINDOW_SIZE
        signal_slice = vibration_signal[start_idx:end_idx]

        # --- 核心：执行连续小波变换 ---
        [cwtmatr, _] = pywt.cwt(signal_slice, scales, WAVENAME, 1.0 / SAMPLING_RATE)
        
        # 取绝对值获取能量矩阵
        power_matrix = np.abs(cwtmatr)
        
        # 为了让图像特征更明显，可以做一个简单的对数归一化增强低能量特征 (可选)
        # power_matrix = np.log(power_matrix + 1)

        # --- 高速保存图像 ---
        # 抛弃缓慢的 plt.figure()，直接使用 plt.imsave 将矩阵映射为彩色热力图
        out_filename = f"{base_name}_slice_{i:04d}.png"
        out_path = os.path.join(OUTPUT_DIR, class_name, out_filename)
        
        # cmap='jet' 是最经典的时频热力图配色 (蓝-绿-黄-红)
        plt.imsave(out_path, power_matrix, cmap='jet')

if __name__ == '__main__':
    make_dirs()
    
    mat_files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith('.mat')]
    print(f"🌟 找到 {len(mat_files)} 个原始数据文件，准备开始炼丹...")
    
    # 加上进度条，因为文件很多，切片也会生成几万张图
    for mat_file in tqdm(mat_files, desc="Processing Files"):
        file_path = os.path.join(RAW_DATA_DIR, mat_file)
        process_file(file_path, mat_file)
        
    print("\n🎉 数据切片与 CWT 图像生成全部完成！请去 dataset_image 文件夹下检查你的成果。")