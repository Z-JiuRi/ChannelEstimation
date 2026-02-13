import argparse
import torch
import numpy as np
import os
import sys
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset

from model import ChannelTransformer
from configs.config_0dB import Config
from utils import nmse_loss

def add_awgn(x, snr_db):
    """
    添加加性高斯白噪声 (AWGN)。
    模拟 LS 估计：仅在导频位置保留 信号+噪声，强制其他位置为 0。
    
    参数:
        x: 输入张量, 形状 (B, C, H, W) 或 (C, H, W)
        snr_db: 信噪比 (dB)
    """
    # 1. 生成掩码 (非零位置视为导频)
    # 假设小于 1e-9 的值原本是 0
    mask = (torch.abs(x) > 1e-9).float()
    
    # 确定计算维度的轴
    # 如果是 4D (B, C, H, W), 对 [1, 2, 3] 求和 (每个样本独立计算)
    # 如果是 3D (C, H, W), 对 [0, 1, 2] 求和 (视为单个样本)
    start_dim = 1 if x.dim() == 4 else 0
    dims = list(range(start_dim, x.dim()))
    
    # 2. 计算信号功率 (仅计算导频位置)
    # keepdim=True 保持维度以便广播，例如 (B, 1, 1, 1)
    num_pilots = torch.sum(mask, dim=dims, keepdim=True)
    
    # 标记包含导频的样本
    has_pilots = (num_pilots > 0)
    
    # 计算平均信号功率 (防止除以 0)
    signal_power = torch.sum(x ** 2, dim=dims, keepdim=True) / torch.clamp(num_pilots, min=1.0)
    
    # 3. 计算噪声标准差
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    sigma = torch.sqrt(noise_power)
    
    # 4. 生成噪声
    noise = torch.randn_like(x) * sigma
    
    # 5. 应用掩码 (保留 信号+噪声 的位置)
    x_noisy = (x + noise) * mask
    
    # 对于没有导频的样本 (全0输入)，保持原样 (全0)
    return torch.where(has_pilots, x_noisy, x)

def test(model_path, data_path, device_name='cuda', batch_size=32, max_samples=50000):
    """
    主测试函数
    """
    # 1. 设备配置
    device = torch.device(device_name if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 2. 加载配置
    config = Config()
    
    # 3. 加载数据
    test_X = os.path.join(data_path, 'test_X.npy')
    test_Y = os.path.join(data_path, 'test_Y.npy')
    
    # 使用 mmap_mode='r' 读取，避免一次性加载所有数据到内存
    data_X = np.load(test_X, mmap_mode='r')
    data_Y = np.load(test_Y, mmap_mode='r')
    
    # 数据量过大时随机采样
    if max_samples is not None and data_X.shape[0] > max_samples:
        print(f"数据量 ({data_X.shape[0]}) 超过限制 {max_samples}，正在随机采样 {max_samples} 条数据...")
        # 为了结果可复现，可以固定随机种子，如果不需要可去掉
        np.random.seed(42) 
        indices = np.random.choice(data_X.shape[0], max_samples, replace=False)
        # 此时会触发实际的数据读取，将选中的数据加载到内存
        data_X = data_X[indices]
        data_Y = data_Y[indices]
    else:
        # 如果没有超过限制，为了提高推理时的 I/O 效率，将数据加载到内存
        # (因为 mmap 在频繁随机访问时可能较慢)
        data_X = np.array(data_X)
        data_Y = np.array(data_Y)

    x_tensor = torch.from_numpy(data_X).float()
    y_tensor = torch.from_numpy(data_Y).float()
    
    # 维度检查与调整: (C, H, W) -> (1, C, H, W)
    if x_tensor.dim() == 3: 
        x_tensor = x_tensor.unsqueeze(0)
        y_tensor = y_tensor.unsqueeze(0)
    
    print(f"数据形状: test_X: {x_tensor.shape} | test_Y: {y_tensor.shape}")
    num_samples = x_tensor.shape[0]

    # 4. 创建 DataLoader
    dataset = TensorDataset(x_tensor, y_tensor)
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 5. 初始化模型
    print("正在初始化模型...")
    try:
        model = ChannelTransformer(config).to(device)
    except Exception as e:
        print(f"模型初始化失败: {e}")
        return
    
    # 6. 加载权重
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
        
    model.eval()
    
    # 7. 推理循环
    total_nmse_loss = 0.0
    processed_samples = 0
    
    # 检查是否需要加噪
    add_noise = hasattr(config, 'SNR_dB') and config.SNR_dB is not None
    if add_noise:
        print(f"将在推理时添加 AWGN, SNR={config.SNR_dB}dB")

    print(f"开始推理 ...")
    
    try:
        with torch.no_grad():
            for batch_x, batch_y in tqdm(dataloader, desc="Inference", unit="batch"):
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                # 添加噪声 (批量处理，更高效)
                if add_noise:
                    batch_x = add_awgn(batch_x, config.SNR_dB)
                
                # 前向传播
                output = model(batch_x)
                
                # 计算 NMSE
                # nmse_loss 返回的是 batch 的平均值
                loss = nmse_loss(output, batch_y)
                
                # 累加总 Loss (还原为 sum)
                current_batch_size = batch_x.size(0)
                total_nmse_loss += loss.item() * current_batch_size
                processed_samples += current_batch_size

    except RuntimeError as e:
        if 'out of memory' in str(e):
            print(f"\n错误: 显存不足 (OOM)。请尝试减小 --batch_size (当前: {batch_size}) 或使用 --device cpu。")
        else:
            print(f"\n运行时错误: {e}")
        return

    # 8. 结果统计
    avg_nmse_loss = total_nmse_loss / num_samples
    avg_nmse_db = 10 * np.log10(avg_nmse_loss)
    
    print("\n" + "=" * 40)
    print(f"测试结果: {os.path.basename(data_path)}")
    print(f"样本总数: {num_samples}")
    print(f"NMSE Loss: {avg_nmse_loss:.8f}")
    print(f"NMSE (dB): {avg_nmse_db:.4f} dB")
    print("=" * 40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="信道估计 NMSE 测试脚本")
    parser.add_argument('--model_path', type=str, help='模型文件路径 (.pth)')
    parser.add_argument('--data_path', type=str, help='输入数据文件夹路径, 需包含 test_X.npy 和 test_Y.npy')
    parser.add_argument('--device', type=str, default='cuda', help='运行设备 (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--max_samples', type=int, default=50000, help='最大测试样本数, 超过则随机采样')
    parser.add_argument('--snr', type=float, default=0.0, help='测试时的信噪比 (dB)')
    
    args = parser.parse_args()
    
    # 更新配置中的 SNR_dB
    Config.SNR_dB = args.snr
    
    test(args.model_path, args.data_path, args.device, args.batch_size, args.max_samples)
