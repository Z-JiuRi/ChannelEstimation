from dataset import ChannelDataset
from model import ChannelTransformer
from solver import Solver
import torch
from utils import set_seed
from accelerate import Accelerator
import argparse

from utils import setup_logging
import logging
from pathlib import Path
import os

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Channel Estimation with Transformer")
    parser.add_argument("--snr", type=float, default=20.0, help="SNR in dB for training")
    args = parser.parse_args()

    if args.snr == 0.0:
        from configs.config_0dB import TrainConfig
    elif args.snr == 10.0:
        from configs.config_10dB import TrainConfig
    elif args.snr == 20.0:
        from configs.config_20dB import TrainConfig

    # 兼容 PEFT 库对 config.get() 的调用
    if 'TrainConfig' in locals():
        if not hasattr(TrainConfig, 'get'):
            def config_get(cls, key, default=None):
                return getattr(cls, key, default)
            setattr(TrainConfig, 'get', classmethod(config_get))
        
        if not hasattr(TrainConfig, 'to_dict'):
            def config_to_dict(cls):
                return {k: v for k, v in cls.__dict__.items() if not k.startswith('__')}
            setattr(TrainConfig, 'to_dict', classmethod(config_to_dict))
    
    # 0. 初始化 Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=TrainConfig.grad_accum_steps,
        mixed_precision='fp16'
    )

    # 设置随机种子
    set_seed(42)

    # 初始化日志系统
    if accelerator.is_main_process:
        log_dir = Path(TrainConfig.checkpoint_dir) / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(log_dir)
        logger.info(f"当前设备: {TrainConfig.device}")
    
    # 1. 准备数据
    try:
        if accelerator.is_main_process:
            logger.info("正在初始化数据集...")
            if hasattr(TrainConfig, 'SNR_dB'):
                logger.info(f"加噪 SNR_db: {TrainConfig.SNR_dB}")
        
        snr_db = getattr(TrainConfig, 'SNR_dB', None)
        train_set = ChannelDataset(TrainConfig.data_root, snr_db=snr_db, mode='train', verbose=accelerator.is_main_process)
        test_set = ChannelDataset(TrainConfig.data_root, snr_db=snr_db, mode='test', verbose=accelerator.is_main_process)
    except Exception as e:
        if accelerator.is_main_process:
            logging.error(f"❌ 数据集错误: {e}")
        exit()

    # 2. 初始化模型
    model = ChannelTransformer(TrainConfig)
    
    # ================= LoRA 微调逻辑 =================
    if getattr(TrainConfig, 'lora_rank', -1) != -1 and getattr(TrainConfig, 'pretrained', None) is not None:
        if accelerator.is_main_process:
            logger.info(f"🔄 检测到 LoRA 配置 (rank={TrainConfig.lora_rank})，准备加载预训练模型: {TrainConfig.pretrained}")
        
        # 1. 加载预训练权重
        try:
            state_dict = torch.load(TrainConfig.pretrained, map_location='cpu', weights_only=True)
            # 如果预训练模型保存的是 unwrapped_model.state_dict()，则直接加载
            # 如果保存包含 key 如 'model'，需要适配。通常 best.pth 是 state_dict。
            msg = model.load_state_dict(state_dict, strict=False)
            if accelerator.is_main_process:
                logger.info(f"✅ 预训练权重加载完毕: {msg}")
        except Exception as e:
            logger.error(f"❌ 加载预训练权重失败: {e}")
            exit()

        # 2. 注入 LoRA
        if accelerator.is_main_process:
            logger.info("🔧 正在注入 LoRA 模块...")

        try:
            from peft import LoraConfig, get_peft_model
            
            peft_config = LoraConfig(
                r=TrainConfig.lora_rank,
                lora_alpha=TrainConfig.lora_rank * 2,
                target_modules=["qkv", "proj"],
                lora_dropout=0.1,
                bias="none"
            )
            
            model = get_peft_model(model, peft_config)
            
            if accelerator.is_main_process:
                model.print_trainable_parameters()
        except ImportError:
            logger.error("❌ 未找到 peft 库，请运行 `pip install peft` 安装")
            exit()
    # ===============================================

    # 计算并打印参数量
    if accelerator.is_main_process:
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"🤖 Transformer 参数量: {params/1e6:.2f} M")

    # 3. 开始训练
    # 传入 Config, 数据集，Solver 会自动处理多卡环境
    solver = Solver(model, TrainConfig, train_set, test_set, accelerator=accelerator)
    solver.train()