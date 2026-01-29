import torch
import random
import numpy as np
import os
import math
from torch.optim.lr_scheduler import _LRScheduler
import logging
from pathlib import Path

def setup_logging(log_dir: Path):
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format=('[%(asctime)s|%(name)s]- %(message)s'),
        datefmt='%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_dir / "output.log"),
            logging.StreamHandler()
        ]
    )


def set_seed(seed=42):
    """ 设置随机种子以保证实验可复现性 """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def nmse_loss(pred, target):
    """ 计算 NMSE """
    mse = torch.sum((pred - target) ** 2, dim=[1, 2, 3])
    power = torch.sum(target ** 2, dim=[1, 2, 3])
    return torch.mean(mse / (power + 1e-10))

def nmse_db(pred, target):
    """ 计算 NMSE (dB) """
    loss = nmse_loss(pred, target)
    return 10 * torch.log10(loss).item()

class CosineAnnealingWarmup(_LRScheduler):
    """
    带线性预热 (Linear Warmup) 的标准余弦退火调度器。
    
    参数:
        optimizer: 优化器
        total_steps (int): 总训练步数
        warmup_steps (int): 预热步数
        min_lr (float): 最小学习率 (既是起始学习率，也是最终学习率)
    """
    def __init__(self, optimizer, total_steps, warmup_steps, min_lr=0.0, last_epoch=-1):
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        current_step = self.last_epoch
        
        # 1. Warmup 阶段: min_lr -> base_lr
        if current_step < self.warmup_steps:
            # 进度 0.0 -> 1.0
            progress = float(current_step) / float(max(1, self.warmup_steps))
            return [
                self.min_lr + (base_lr - self.min_lr) * progress
                for base_lr in self.base_lrs
            ]
        
        # 2. Cosine Annealing 阶段: base_lr -> min_lr
        else:
            # 计算退火阶段的进度 (0.0 -> 1.0)
            progress = float(current_step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
            progress = min(progress, 1.0) # 限制最大为 1
            
            # 余弦衰减系数: 1.0 -> 0.0
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            
            return [
                self.min_lr + (base_lr - self.min_lr) * cosine_decay
                for base_lr in self.base_lrs
            ]