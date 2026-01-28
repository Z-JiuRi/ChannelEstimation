import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from utils import nmse_loss, nmse_db, CosineAnnealingWarmup 
from accelerate import Accelerator
from torch.utils.tensorboard import SummaryWriter
import logging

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
            self.writer = SummaryWriter(log_dir=os.path.join(config.checkpoint_dir, 'logs'))
        else:
            self.writer = None

        # 4. 学习率调度器配置 [关键修改]
        # 注意：多卡训练时，prepare 之后 loader 长度会变 (len / num_processes)
        # 我们需要在 prepare 之后获取正确的 steps，或者在这里除以 num_processes
        num_steps_per_epoch = len(self.train_loader) // self.accelerator.num_processes
        total_steps = num_steps_per_epoch * config.epochs
        warmup_steps = int(num_steps_per_epoch * config.warmup_epochs)
        
        # 使用单纯的 CosineAnnealingWarmup
        self.scheduler = CosineAnnealingWarmup(
            self.optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr=config.min_lr
        )
        
        # 5. Accelerator 准备
        self.model, self.optimizer, self.train_loader, self.test_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.test_loader, self.scheduler
        )
        
        if self.accelerator.is_main_process:
            os.makedirs(config.checkpoint_dir, exist_ok=True)
            print(f"配置: Batch={config.batch_size}, LR={config.lr}, Steps={total_steps}, Warmup={warmup_steps}")

    def train(self):
        min_nmse_val = float('inf')
        
        if self.accelerator.is_main_process:
            print("🚀 开始训练 (Standard Cosine Warmup)...")
        
        for epoch in range(self.config.epochs):
            self.model.train()
            train_loss = 0.0
            
            loop = tqdm(self.train_loader, desc=f"Ep {epoch+1}/{self.config.epochs}", disable=not self.accelerator.is_main_process)
            
            for x, y in loop:
                with self.accelerator.accumulate(self.model):
                    pred = self.model(x)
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
                    loop.set_postfix(mse=loss.item(), lr=current_lr)
            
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
                
                print(f"   [Epoch {epoch+1}] Train MSE: {avg_train_loss:.6f} | Val NMSE: {val_db:.2f} dB")

                if val_loss < min_nmse_val:
                    min_nmse_val = val_loss
                    unwrapped_model = self.accelerator.unwrap_model(self.model)
                    torch.save(unwrapped_model.state_dict(), os.path.join(self.config.checkpoint_dir, 'best_transformer.pth'))
        
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            self.writer.close()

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