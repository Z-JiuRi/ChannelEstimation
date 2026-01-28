from config import TrainConfig
from dataset import ChannelDataset
from model import ChannelTransformer
from solver import Solver
import torch
from utils import set_seed

if __name__ == '__main__':
    # 设置随机种子
    set_seed(42)

    print(f"当前设备: {TrainConfig.device}")
    
    # 1. 准备数据
    try:
        print("正在初始化数据集...")
        if hasattr(TrainConfig, 'SNR_dB'):
            print(f"加噪 SNR_db: {TrainConfig.SNR_dB}")
        
        train_set = ChannelDataset(TrainConfig.data_root, mode='train')
        test_set = ChannelDataset(TrainConfig.data_root, mode='test')
    except Exception as e:
        print(f"❌ 数据集错误: {e}")
        exit()

    # 2. 初始化模型
    model = ChannelTransformer(TrainConfig)
    
    # 计算并打印参数量
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🤖 Transformer 参数量: {params/1e6:.2f} M")

    # 3. 开始训练
    # 传入 Config, 数据集，Solver 会自动处理多卡环境
    solver = Solver(model, TrainConfig, train_set, test_set)
    solver.train()