import torch

class TrainConfig:
    # ================= 路径配置 =================
    # 数据集根目录 (请确认此路径存在)
    data_root = '/storage/hujiacong/zxd/datasets/deepmimo/ChannelEstimation/datasets/city_0_newyork_28'
    # 实验保存路径 (模型权重、日志)
    checkpoint_dir = 'exps/exp1_20db'
    
    # ================= 硬件配置 =================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ================= 训练超参数 =================
    batch_size = 100
    grad_accum_steps = 1   # 梯度累积步数，显存不足时可调大 (如 4)
    epochs = 500
    SNR_dB = 20            # 信噪比 (dB)，用于给原始无噪数据添加噪声
    
    # 学习率配置
    lr = 5e-4                       # 初始学习率 (Transformer 通常比 CNN 小)
    min_lr = 1e-6                   # 最小学习率 (余弦退火终点)
    weight_decay = 1e-4             # 权重衰减 (防止过拟合)
    warmup_epochs = 0.1 *  epochs   # 预热轮数 (对 Transformer 收敛至关重要)
    
    # ================= 模型参数 (Swin) =================
    in_channels = 2        # 输入通道 (实部, 虚部)
    out_channels = 2       # 输出通道
    embed_dim = 256         # 嵌入维度 (Swin 默认为 96)
    depths = [4, 4, 8, 4]  # 各 Stage 的层数 (Swin 标准配置)
    num_heads = [8, 8, 8, 8] # 各 Stage 的注意力头数
    
    window_size = 16        # 窗口大小
    mlp_ratio = 4.0        # MLP 扩展倍率
    drop_path_rate = 0.1   # 随机深度丢弃率