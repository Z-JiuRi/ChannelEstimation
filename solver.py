import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from utils import nmse_loss, nmse_db, CosineAnnealingWarmup 
from accelerate import Accelerator
from torch.utils.tensorboard import SummaryWriter
import logging
logger = logging.getLogger(__name__)


class Solver:
    def __init__(self, model, config, train_set, test_set, accelerator=None):
        # 1. 初始化 Accelerator
        if accelerator is None:
            self.accelerator = Accelerator(
                gradient_accumulation_steps=config.grad_accum_steps,
                mixed_precision='fp16'
            )
        else:
            self.accelerator = accelerator
        
        self.config = config
        
        # 2. 数据加载
        self.train_loader = DataLoader(
            train_set, 
            batch_size=config.batch_size, 
            shuffle=True, 
            num_workers=4, 
            pin_memory=True
        )
        self.test_loader = DataLoader(
            test_set, 
            batch_size=config.batch_size, 
            shuffle=False, 
            num_workers=4, 
            pin_memory=True
        )
        
        self.model = model
        self.criterion = nn.MSELoss()
        
        # 3. 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=config.lr, 
            weight_decay=config.weight_decay
        )
        
        # TensorBoard
        if self.accelerator.is_main_process:
            self.writer = SummaryWriter(log_dir=os.path.join(config.exp_dir, 'logs'))
        else:
            self.writer = None

        # 4. Accelerator 准备 (先准备模型和数据，再计算 Scheduler)
        self.model, self.optimizer, self.train_loader, self.test_loader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.test_loader
        )

        # 5. 学习率调度器配置
        # 此时 self.train_loader 已经被 Accelerator 处理过，其长度 len() 反映了每个 Epoch 实际运行的步数
        # 无需手动除以 num_processes，直接使用 len(self.train_loader) 即可
        num_steps_per_epoch = len(self.train_loader)
        total_steps = num_steps_per_epoch * config.epochs
        warmup_steps = int(num_steps_per_epoch * config.warmup_epochs)
        
        # 使用单纯的 CosineAnnealingWarmup
        self.scheduler = CosineAnnealingWarmup(
            self.optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr=config.min_lr
        )
        
        # [DEBUG] 打印详细的步数信息
        if self.accelerator.is_main_process:
            logger.info(f"======== Scheduler Debug Info ========")
            logger.info(f"Num Processes: {self.accelerator.num_processes}")
            logger.info(f"Len(Loader) (per process): {len(self.train_loader)}")
            logger.info(f"Epochs: {config.epochs}")
            logger.info(f"Total Steps (per process): {total_steps}")
            logger.info(f"Warmup Steps: {warmup_steps}")
            logger.info(f"Warmup Epochs: {config.warmup_epochs}")
            logger.info(f"======================================")
        
        if self.accelerator.is_main_process:
            os.makedirs(config.exp_dir, exist_ok=True)
            logger.info(f"配置: Batch={config.batch_size}, LR={config.lr}, Steps={total_steps}, Warmup={warmup_steps}")

    def _get_inner_model(self):
        """
        获取最底层的模型实例，处理 DDP 和 PEFT/LoRA 包装
        """
        model = self.accelerator.unwrap_model(self.model)
        
        # 循环解包 PEFT/LoRA 结构
        # PeftModel -> base_model -> model
        while True:
            if hasattr(model, 'base_model'):
                model = model.base_model
            elif hasattr(model, 'model') and not isinstance(model, (nn.ModuleList, nn.Sequential)):
                # 注意：避免误判 nn.ModuleList 等包含 model 属性的情况(虽然通常没有)
                # LoraModel 有 .model 属性指向原模型
                model = model.model
            else:
                break
        return model

    def train(self):
        min_nmse_val = float('inf')
        
        if self.accelerator.is_main_process:
            logger.info("🚀 开始训练 (Standard Cosine Warmup)...")
        
        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            
            # 仅在最后一个 epoch 开启保存 encoder 输出
            epoch_encoder_outputs = [] # 用于收集当前 Epoch 所有 Batch 的输出
            if epoch == self.config.epochs:
                # 处理 DDP/Accelerator/PEFT 包装的情况
                inner_model = self._get_inner_model()
                if hasattr(inner_model, 'save_encoder'):
                    inner_model.save_encoder = True
                    if self.accelerator.is_main_process:
                        logger.info("已开启 Encoder 输出保存功能 (Last Epoch)")

            train_loss = 0.0
            
            loop = tqdm(self.train_loader, desc=f"Ep {epoch}/{self.config.epochs}", disable=not self.accelerator.is_main_process)
            
            for x, y in loop:
                with self.accelerator.accumulate(self.model):
                    pred = self.model(x)
                    
                    # [新增] 收集 Encoder 输出
                    if epoch == self.config.epochs:
                         inner_model = self._get_inner_model()
                         if hasattr(inner_model, 'current_encoder_output') and inner_model.current_encoder_output is not None:
                             # 立即 detach 并转移到 CPU 内存，防止显存爆炸
                             epoch_encoder_outputs.append(inner_model.current_encoder_output)
                             # 清空引用，释放显存
                             inner_model.current_encoder_output = None

                    loss = self.criterion(pred, y)
                    
                    self.accelerator.backward(loss)
                    
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1)
                    
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    
                    # 按 Step 更新 Scheduler
                    if not self.accelerator.optimizer_step_was_skipped:
                         self.scheduler.step()
                
                train_loss += loss.item() 
                
                if self.accelerator.is_main_process:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    loop.set_postfix(
                        mse=f"{loss.item():.4e}", 
                        lr=f"{current_lr:.4e}"
                    )
            
            # 记录日志
            if self.accelerator.is_main_process:
                avg_train_loss = train_loss / len(self.train_loader)
                self.writer.add_scalar('Loss/train', avg_train_loss, epoch)
                self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], epoch)
            
            # 验证
            val_loss, val_db = self.validate()
            
            if self.accelerator.is_main_process:
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('NMSE_dB/val', val_db, epoch)
                
                logger.info(f"[Epoch {epoch}] Train MSE: {avg_train_loss:.4e} | Val NMSE: {val_db:.4e} dB")

                if val_loss < min_nmse_val:
                    min_nmse_val = val_loss
                    unwrapped_model = self.accelerator.unwrap_model(self.model)
                    torch.save(unwrapped_model.state_dict(), os.path.join(self.config.exp_dir, 'best.pth'))
            
            # [新增] 保存最后一个 Epoch 的 Encoder 输出
            if epoch == self.config.epochs and len(epoch_encoder_outputs) > 0:
                if self.accelerator.is_main_process:
                    logger.info("正在合并并保存 Encoder 输出...")
                
                # 合并所有 Batch
                all_encoder_feats = torch.cat(epoch_encoder_outputs, dim=0)
                
                # 保存
                # 注意：如果是多卡训练，这里只保存了当前进程的数据。
                # 如果需要保存所有卡的数据，需要使用 self.accelerator.gather(all_encoder_feats)
                # 鉴于数据量可能很大，gather 可能导致 OOM，这里仅保存当前进程的数据，并在文件名中加入 rank 标识
                
                save_name = f'encoder_outputs_epoch_{epoch}_rank_{self.accelerator.process_index}.pth'
                save_path = os.path.join(self.config.exp_dir, save_name)
                torch.save(all_encoder_feats, save_path)
                
                if self.accelerator.is_main_process:
                    logger.info(f"Encoder 输出已保存至: {save_path} (Shape: {all_encoder_feats.shape})")

        self.accelerator.wait_for_everyone()
        
        # [新增] 主进程合并所有 Rank 的文件
        if self.accelerator.is_main_process and epoch_encoder_outputs:
            logger.info("正在合并所有 Rank 的 Encoder 输出文件...")
            full_data = []
            temp_files = []
            try:
                # 遍历所有进程
                for rank in range(self.accelerator.num_processes):
                    rank_file = os.path.join(self.config.exp_dir, f'encoder_outputs_epoch_{self.config.epochs}_rank_{rank}.pth')
                    if os.path.exists(rank_file):
                        data = torch.load(rank_file, map_location='cpu', weights_only=True)
                        full_data.append(data)
                        temp_files.append(rank_file)
                    else:
                        logger.warning(f"缺失 Rank {rank} 的文件: {rank_file}")
                
                if full_data:
                    # 合并
                    full_tensor = torch.cat(full_data, dim=0)
                    final_path = os.path.join(self.config.exp_dir, 'encoder_output.pth')
                    torch.save(full_tensor, final_path)
                    logger.info(f"✅ 完整 Encoder 输出已保存: {final_path} (Total Shape: {full_tensor.shape})")
                    
                    # 清理临时文件
                    for f in temp_files:
                        os.remove(f)
                    logger.info("已清理 Rank 分片文件。")
            except Exception as e:
                logger.error(f"合并文件时出错: {e}")

        if self.accelerator.is_main_process:
            self.writer.close()
            
        # 显式销毁进程组以消除 PyTorch 2.4+ 的警告
        if dist.is_initialized():
            dist.destroy_process_group()

    def validate(self):
        self.model.eval()
        total_nmse = 0.0
        count = 0
        
        with torch.no_grad():
            for x, y in self.test_loader:
                pred = self.model(x)
                all_pred, all_y = self.accelerator.gather_for_metrics((pred, y))
                batch_nmse = nmse_loss(all_pred, all_y)
                total_nmse += batch_nmse.item()
                count += 1
                
        avg_nmse = total_nmse / count
        return avg_nmse, 10 * torch.log10(torch.tensor(avg_nmse)).item()