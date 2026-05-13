from dataset import ChannelDataset
from model import ChannelTransformer
from solver import Solver
import torch
torch.cuda.empty_cache()
from utils import set_seed
from accelerate import Accelerator
import argparse
import shutil

from utils import setup_logging
import logging
from pathlib import Path
import os

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Channel Estimation with Transformer")
    parser.add_argument("--snr", type=float, default=20.0, help="SNR in dB for training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--scen_name", type=str, default='city_28_mumbai_3p5', help="Scenario name for dataset")
    args = parser.parse_args()

    if args.snr == 0.0:
        from configs.config_0dB import Config as cfg
    elif args.snr == 10.0:
        from configs.config_10dB import Config as cfg
    elif args.snr == 20.0:
        from configs.config_20dB import Config as cfg

    # 更新配置
    cfg.seed = args.seed
    
    cfg.data_root = f"/storage/hujiacong/zxd/datasets/deepmimo/ChannelEstimation/datasets/train/{args.scen_name}"
    cfg.exp_dir = f"exps/lora/{int(args.snr)}dB/seed{cfg.seed}/{args.scen_name}"
    
    # cfg.data_root = f"/storage/hujiacong/zxd/datasets/deepmimo/ChannelEstimation/datasets/base"
    # cfg.exp_dir = f"exps/base/{int(args.snr)}dB/seed{cfg.seed}/{args.scen_name}"

    # 兼容 PEFT 库对 config.get() 的调用
    if 'cfg' in locals():
        if not hasattr(cfg, 'get'):
            def config_get(cls, key, default=None):
                return getattr(cls, key, default)
            setattr(cfg, 'get', classmethod(config_get))
        
        if not hasattr(cfg, 'to_dict'):
            def config_to_dict(cls):
                return {k: v for k, v in cls.__dict__.items() if not k.startswith('__')}
            setattr(cfg, 'to_dict', classmethod(config_to_dict))
    
    # 0. 初始化 Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.grad_accum_steps,
        mixed_precision='fp16'
    )

    # 设置随机种子
    set_seed(cfg.seed)

    # 初始化日志系统
    if accelerator.is_main_process:
        log_dir = Path(cfg.exp_dir) / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(log_dir)
        logger.info(f"当前设备: {cfg.device}")
        
        # 保存配置到本地
        if args.snr == 0:
            shutil.copy('configs/config_0dB.py', f'{cfg.exp_dir}/config.py')
        elif args.snr == 10:
            shutil.copy('configs/config_10dB.py', f'{cfg.exp_dir}/config.py')
        elif args.snr == 20:
            shutil.copy('configs/config_20dB.py', f'{cfg.exp_dir}/config.py')
        
    # 1. 准备数据
    try:
        if accelerator.is_main_process:
            logger.info("正在初始化数据集...")
            if hasattr(cfg, 'SNR_dB'):
                logger.info(f"加噪 SNR_db: {cfg.SNR_dB}")
        
        snr_db = getattr(cfg, 'SNR_dB', None)
        train_set = ChannelDataset(cfg.data_root, snr_db=snr_db, mode='train', verbose=accelerator.is_main_process)
        test_set = ChannelDataset(cfg.data_root, snr_db=snr_db, mode='test', verbose=accelerator.is_main_process)
    except Exception as e:
        if accelerator.is_main_process:
            logging.error(f"❌ 数据集错误: {e}")
        exit()

    # 2. 初始化模型
    try:
        if accelerator.is_main_process:
            logger.info("正在初始化模型...")
        model = ChannelTransformer(cfg)
    except Exception as e:
        if accelerator.is_main_process:
            logging.error(f"❌ 模型初始化错误: {e}")
        exit()
    
    # ================= LoRA 微调逻辑 =================
    if getattr(cfg, 'lora_rank', -1) != -1 and getattr(cfg, 'pretrained', None) is not None:
        if accelerator.is_main_process:
            logger.info(f"🔄 检测到 LoRA 配置 (rank={cfg.lora_rank})，准备加载预训练模型: {cfg.pretrained}")
        
        # 1. 加载预训练权重
        try:
            state_dict = torch.load(cfg.pretrained, map_location='cpu', weights_only=True)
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
            
            # 动态生成 target_modules，只包含 decoder_layers 中的 mlp 层
            target_modules = []
            for name, module in model.named_modules():
                # 检查是否在 decoder_layers 中且是 mlp 的线性层
                if "decoder_layers" in name and ("mlp.0" in name or "mlp.2" in name):
                    if isinstance(module, torch.nn.Linear):
                        target_modules.append(name)
            
            if accelerator.is_main_process:
                logger.info(f"LoRA Target Modules (Decoder Only): {target_modules}")

            peft_config = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_rank * 2,
                # target_modules=["qkv", "proj"],
                target_modules=target_modules,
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
    try:
        if accelerator.is_main_process:
            logger.info("🚀 开始训练...")
        
        # 传入 Config, 数据集，Solver 会自动处理多卡环境
        solver = Solver(model, cfg, train_set, test_set, accelerator=accelerator)
        solver.train()
    except Exception as e:
        if accelerator.is_main_process:
            logging.error(f"❌ 训练过程中出错: {e}")
        exit()
