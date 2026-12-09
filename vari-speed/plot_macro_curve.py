import scipy.io as sio
import numpy as np
import pywt
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# 1. 加载包含升速数据的 mat 文件 (比如 I-A-1.mat)
mat_path = './raw_data/I-A-1.mat'
data = sio.loadmat(mat_path)
sig = data['Channel_1'].flatten()

# 2. 降采样 (极度关键！否则内存爆炸)
# 原始 200kHz 采样率太高，为了看宏观趋势，我们每隔 40 个点取一个，降到 5000Hz
down_sig = sig[::40] 
fs_new = 5000  
time_axis = np.linspace(0, 10, len(down_sig)) # 总长 10 秒

# 3. 计算小波变换
fc = pywt.central_frequency('cgau8')
scales = 2 * fc * 64 / np.arange(64, 0, -1)
[cwtmatr, freqs] = pywt.cwt(down_sig, scales, 'cgau8', 1.0 / fs_new)

# 4. 画图
plt.figure(figsize=(12, 6))
plt.contourf(time_axis, freqs, np.abs(cwtmatr), levels=100, cmap='jet')
plt.title('宏观变工况时频图 (10秒全局视角 - 故障特征频率随转速上升)', fontsize=16)
plt.xlabel('时间 (秒)', fontsize=14)
plt.ylabel('频率 (Hz)', fontsize=14)
plt.colorbar(label='能量')
plt.tight_layout()
plt.savefig('Macro_CWT_Curve.png', dpi=300)
plt.show()