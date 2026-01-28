import torch
from torch.utils.data import Dataset
from config import TrainConfig
import numpy as np
import glob
import os
from tqdm import tqdm

class ChannelDataset(Dataset):
    def __init__(self, root_dir, mode='train', verbose=True):
        self.mode = mode
        # 搜索匹配的文件
        search_pattern = os.path.join(root_dir, f"**/{mode}_X.npy")
        x_files = glob.glob(search_pattern, recursive=True)
        
        if not x_files:
            raise FileNotFoundError(f"未在 {root_dir} 找到 {mode}_X.npy 文件")

        self.data_x_list = []
        self.data_y_list = []
        
        if verbose:
            print(f"正在加载 {mode} 数据...")
        
        iterator = tqdm(x_files, desc=f"Loading {mode}") if verbose else x_files
        for x_path in iterator:
            y_path = x_path.replace(f'{mode}_X', f'{mode}_Y')
            if os.path.exists(y_path):
                # 使用 mmap_mode='r' 可以避免一次性读取所有文件到内存 (如果内存不够)
                try:
                    self.data_x_list.append(np.load(x_path))
                    self.data_y_list.append(np.load(y_path))
                except Exception as e:
                    if verbose:
                        print(f"⚠️ 加载错误 {x_path}: {e}")
        
        if not self.data_x_list:
            raise RuntimeError("未加载到任何有效数据对！")

        # 拼接数据 (注意内存占用)
        self.data_x = np.concatenate(self.data_x_list, axis=0)
        self.data_y = np.concatenate(self.data_y_list, axis=0)
        
        # 清理列表释放引用
        del self.data_x_list
        del self.data_y_list
        
        if verbose:
            print(f"[{mode}] 数据加载完毕: shape={self.data_x.shape}")

    def __len__(self): 
        return len(self.data_x)

    def __getitem__(self, idx):
        # 在此处转换为 Tensor，避免在 __init__ 中转换占用大量显存/内存
        x = torch.from_numpy(self.data_x[idx]).float()
        y = torch.from_numpy(self.data_y[idx]).float()

        # 根据 Config 添加噪声
        if hasattr(TrainConfig, 'SNR_dB'):
             x = self.add_awgn(x, TrainConfig.SNR_dB)

        return x, y

    def add_awgn(self, x, snr_db):
        """
        x: (2, H, W) 
        方案 A: 模拟 LS 估计，仅在导频位置保留 信号+噪声，其余位置强制为 0
        """
        # 1. 动态生成掩码 (Mask)
        # 因为你的数据经过了归一化和浮点运算，非导频位置可能不是严格的 0，而是 0.00000...
        # 用一个极小阈值来提取导频位置
        mask = (torch.abs(x) > 1e-9).float()
        
        # 2. 计算信号功率 (只计算导频点，忽略 0 的位置)
        # 避免把大量的 0 算入平均值，导致算出的噪声功率偏小
        num_pilots = torch.sum(mask)
        if num_pilots == 0: return x # 防止全0异常
        
        signal_power = torch.sum(x ** 2) / num_pilots
        
        # 3. 计算噪声标准差
        noise_power = signal_power / (10 ** (snr_db / 10.0))
        sigma = torch.sqrt(noise_power)
        
        # 4. 生成噪声并加到信号上
        noise = torch.randn_like(x) * sigma
        
        # 5. 【关键步骤】应用掩码
        # 只保留导频位置的 (信号 + 噪声)，非导频位置强制置回 0
        x_noisy = (x + noise) * mask
        
        return x_noisy