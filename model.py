import torch
import torch.nn as nn
import torch.nn.functional as F

def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    """
    随机深度 (Stochastic Depth) 实现
    在残差块的主路径中随机丢弃样本
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    # 处理不同维度的张量，不仅限于 2D ConvNets
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor

class DropPath(nn.Module):
    """ Drop paths (Stochastic Depth) 模块封装 """
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob,3):0.3f}'

# ==========================================
# 基础组件：窗口注意力机制 (Window Attention)
# ==========================================
class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 相对位置偏置 (Relative Position Bias) 表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        
        # 生成成对的相对位置索引
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # [2, Wh, Ww]
        coords_flatten = torch.flatten(coords, 1)  # [2, Wh*Ww]
        
        # 计算相对坐标
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :] 
        relative_coords = relative_coords.permute(1, 2, 0).contiguous() # [Wh*Ww, Wh*Ww, 2]
        
        # 偏移坐标使其从 0 开始
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        
        relative_position_index = relative_coords.sum(-1) # [Wh*Ww, Wh*Ww]
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x):
        B_, N, C = x.shape
        # 计算 Q, K, V
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 获取相对位置偏置
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1)  # [Wh*Ww, Wh*Ww, nH]
        
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # [nH, Wh*Ww, Wh*Ww]
        
        # 使用 PyTorch 的高效注意力 (FlashAttention/SDPA)
        # 这里的 attn_mask 是加性掩码 (Additive Mask)
        # 形状调整为 [1, num_heads, N, N] 以支持广播
        x = F.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=relative_position_bias.unsqueeze(0), 
            dropout_p=0.0
        )

        x = x.transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x

# ==========================================
# Swin Transformer 模块
# ==========================================
class SwinBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=8, shift_size=0, mlp_ratio=4., drop_path=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads)
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def window_partition(self, x, window_size):
        """ 将特征图分割成窗口 """
        B, H, W, C = x.shape
        x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, C)
        return windows

    def window_reverse(self, windows, window_size, H, W):
        """ 将窗口合并回特征图 """
        B = int(windows.shape[0] / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x

    def forward(self, x):
        # x: [B, H, W, C]
        H, W = x.shape[1], x.shape[2]
        shortcut = x
        x = self.norm1(x)

        # 1. 循环移位 (Cyclic Shift) - 用于 Shifted Window Attention
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # 2. 窗口分割
        x_windows = self.window_partition(shifted_x, self.window_size)
        
        # 3. 窗口注意力计算 (W-MSA / SW-MSA)
        attn_windows = self.attn(x_windows)
        
        # 4. 窗口合并
        shifted_x = self.window_reverse(attn_windows, self.window_size, H, W)

        # 5. 反向移位
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        # 残差连接 + DropPath
        x = shortcut + self.drop_path(x)
        
        # MLP 部分
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

# ==========================================
# 主模型：残差 Swin Transformer
# ==========================================
class ChannelTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        dim = config.embed_dim
        
        # 1. 浅层特征提取 (Conv)
        self.head = nn.Conv2d(config.in_channels, dim, 3, 1, 1)
        
        # 2. 深层 Transformer 特征提取
        self.layers = nn.ModuleList()
        num_blocks = sum(config.depths)
        
        # 随机深度的衰减规则 (随深度增加丢弃率)
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, num_blocks)]
        
        idx = 0
        for i_layer, depth in enumerate(config.depths):
            for i_block in range(depth):
                self.layers.append(
                    SwinBlock(
                        dim=dim, 
                        num_heads=config.num_heads[i_layer], 
                        window_size=config.window_size,
                        # 偶数块不移位，奇数块移位
                        shift_size=0 if (i_block % 2 == 0) else config.window_size // 2,
                        mlp_ratio=config.mlp_ratio,
                        drop_path=dpr[idx]
                    )
                )
                idx += 1
        
        self.norm = nn.LayerNorm(dim)
        
        # 3. 重建层 (Conv)
        self.tail = nn.Conv2d(dim, config.out_channels, 3, 1, 1)

    def forward(self, x):
        # x: [B, 2, H, W]
        identity = x
        
        # Head: Conv 提取特征 -> [B, C, H, W]
        feat = self.head(x)
        
        # Body: Transformer (需要维度排列为 B, H, W, C)
        feat_in = feat.permute(0, 2, 3, 1) 
        
        for layer in self.layers:
            feat_in = layer(feat_in)
            
        feat_out = self.norm(feat_in)
        feat_out = feat_out.permute(0, 3, 1, 2) # 恢复为 [B, C, H, W]
        
        # Tail: 重建
        out = self.tail(feat_out)
        
        # 全局残差学习 (Global Residual Learning)
        return out + identity
