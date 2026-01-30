import torch

class Config:
    # ================= 路径配置 =================
    # 数据集根目录 (请确认此路径存在)
    data_root = '/storage/hujiacong/zxd/datasets/deepmimo/ChannelEstimation/datasets/city_45_stockholm_3p5'
    # 实验保存路径 (模型权重、日志)
    exp_dir = 'exps/lora/exp1_0db_city_45_stockholm_3p5_mlp'
    
    # ================= 硬件配置 =================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ================= 训练超参数 =================
    batch_size = 244
    grad_accum_steps = 1   # 梯度累积步数，显存不足时可调大 (如 4)
    epochs = 200
    SNR_dB = 0            # 信噪比 (dB)，用于给原始无噪数据添加噪声
    seed = 42             # 随机种子，确保可复现性
    
    # 学习率配置
    lr = 5e-4                       # 初始学习率 (Transformer 通常比 CNN 小)
    min_lr = 1e-6                   # 最小学习率 (余弦退火终点)
    weight_decay = 1e-4             # 权重衰减 (防止过拟合)
    warmup_epochs = 0.1 *  epochs   # 预热轮数 (对 Transformer 收敛至关重要)
    
    # ================= 模型参数 (Swin Tiny) =================
    in_channels = 2        # 输入通道 (实部, 虚部)
    out_channels = 2       # 输出通道
    embed_dim = 96         # 嵌入维度 (Swin-Tiny 默认为 96，原代码 256 偏大，可根据显存调整)
    depths = [2, 2, 6, 2]  # 各 Stage 的层数 (Swin-Tiny 标准配置，原代码 [4,4,4] 为自定义)
    num_heads = [3, 6, 12, 24] # 各 Stage 的注意力头数
    
    window_size = 8        # 窗口大小
    mlp_ratio = 4.0        # MLP 扩展倍率
    drop_path_rate = 0.1   # 随机深度丢弃率

    # ================= LoRA & Pretrained =================
    lora_rank = 8
    pretrained = "exps/exp1_0db/best.pth" # 替换为你实际的权重路径