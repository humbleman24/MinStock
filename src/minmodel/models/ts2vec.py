from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

def generate_binomial_mask(batch_size: int, seq_len: int, p: float = 0.5, device=torch.device('cpu')) -> torch.Tensor:
    """生成二项分布的时间步 Mask"""
    return torch.bernoulli(torch.full((batch_size, seq_len), p, device=device)).bool()


class Conv1dPad(nn.Module):
    """
    处理因果填充(Causal Padding)和对称填充(Symmetric Padding)的卷积层封装。
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.padding_size = dilation * (kernel_size - 1)
        # 如果是 causal，Conv1d 本身不 pad，由 F.pad 提前在左侧补齐
        # 如果非 causal，采用对称 padding（左右各一半）
        conv_pad = 0 if causal else self.padding_size // 2
        
        self.conv = nn.Conv1d(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size, 
            padding=conv_pad, 
            dilation=dilation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal:
            # 仅在时间维度(最后一个维度)的左侧填充，右侧不填充
            x = F.pad(x, (self.padding_size, 0))
        return self.conv(x)


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float, causal: bool = True) -> None:
        super().__init__()
        self.net = nn.Sequential(
            Conv1dPad(channels, channels, kernel_size=3, dilation=dilation, causal=causal),
            nn.GELU(),
            nn.Dropout(dropout),
            Conv1dPad(channels, channels, kernel_size=3, dilation=dilation, causal=causal),
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.net(x) + x))


class TSEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 128,
        depth: int = 10,
        dropout: float = 0.1,
        causal: bool = True,
    ) -> None:
        super().__init__()
        # Input projection 保持 kernel_size=3 且根据 causal 判断 padding
        self.input_projection = Conv1dPad(input_dim, hidden_dim, kernel_size=3, dilation=1, causal=causal)
        self.blocks = nn.ModuleList(
            ResidualDilatedBlock(hidden_dim, dilation=2**i, dropout=dropout, causal=causal)
            for i in range(depth)
        )
        self.output_projection = nn.Conv1d(hidden_dim, output_dim, kernel_size=1)

    def forward(self, x: torch.Tensor, mask: str | torch.Tensor | None = None) -> torch.Tensor:
        # Input: [batch, time, features] -> [batch, features, time]
        x = x.transpose(1, 2)
        x = self.input_projection(x)

        x = x.transpose(1, 2)
        if mask == 'binomial':
            mask_tensor = generate_binomial_mask(x.size(0), x.size(1), p=0.5, device=x.device)
            # 被 mask 的地方置 0
            x = x.masked_fill(~mask_tensor.unsqueeze(-1), 0.0)
        elif isinstance(mask, torch.Tensor):
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        x = x.transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = self.output_projection(x)
        # Output: [batch, time, features]
        return x.transpose(1, 2)


def take_per_row(x: torch.Tensor, offsets: torch.Tensor, length: int) -> torch.Tensor:

    batch_size = x.size(0)
    row_idx = torch.arange(batch_size, device=x.device).unsqueeze(1).expand(-1, length)
    col_idx = offsets.unsqueeze(1) + torch.arange(length, device=x.device)
    
    return x[row_idx, col_idx]


def instance_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    B, T = z1.size(0), z1.size(1)
    if B == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=0)  # 2B x T x C
    z = z.transpose(0, 1)  # BT x 2B x C
    sim = torch.matmul(z, z.transpose(1, 2))  # T x 2B x 2B
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]    # T x 2 x (2B-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    
    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss

def temporal_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    B, T = z1.size(0), z1.size(1)
    if T == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=1)  # B x 2T x C
    sim = torch.matmul(z, z.transpose(1, 2))  # B x 2T x 2T
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]    # B x 2T x (2T-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    
    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss

def hierarchical_contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    alpha: float = 0.5,
    temporal_unit: int = 0,
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=z1.device)
    depth = 0

    while z1.size(1) > 1 and z2.size(1) > 1:
        if alpha != 0:
            loss = loss + alpha * instance_contrastive_loss(z1, z2)
        if depth >= temporal_unit and alpha != 1:
            loss = loss + (1 - alpha) * temporal_contrastive_loss(z1, z2)

        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
        depth += 1

    if z1.size(1) == 1 and z2.size(1) == 1 and alpha != 0:
        loss = loss + alpha * instance_contrastive_loss(z1, z2)

    return loss / max(depth + 1, 1)


class TS2Vec(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 128,
        depth: int = 10,
        dropout: float = 0.1,
        causal: bool = True,  # 新增控制参数
    ) -> None:
        super().__init__()
        self.encoder = TSEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            depth=depth,
            dropout=dropout,
            causal=causal,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    @torch.no_grad()
    def encode(self, x: torch.Tensor, pooling: str = "mean") -> torch.Tensor:
        z = self.encoder(x)
        if pooling == "mean":
            return z.mean(dim=1)
        if pooling == "max":
            return z.max(dim=1).values
        return z

    def training_loss(self, x: torch.Tensor, temporal_unit: int = 0) -> torch.Tensor:
        batch_size, ts_l, _ = x.shape
        
        # 1. 计算对齐模板（模具）
        # 增加基于真实序列长度的安全保护，防止少于 32 根 K线时 randint 报错崩溃
        min_crop_l = 2 ** (temporal_unit + 1)
        safe_low = min(min_crop_l, ts_l)
        crop_l = torch.randint(low=safe_low, high=ts_l + 1, size=(1,)).item()
        crop_left = torch.randint(0, ts_l - crop_l + 1, size=(1,)).item()
        crop_right = crop_left + crop_l
        crop_eleft = torch.randint(0, crop_left + 1, size=(1,)).item()
        crop_eright = torch.randint(crop_right, ts_l + 1, size=(1,)).item()
        
        # 2. 生成每一行的随机漂移量（Offset）
        offsets = torch.randint(low=-crop_eleft, high=ts_l - crop_eright + 1, size=(batch_size,), device=x.device)
        
        # 3. View 1 的截取（带历史上下文）
        eleft_offset = offsets + crop_eleft
        length1 = crop_right - crop_eleft
        view_a = take_per_row(x, eleft_offset, length1)
        
        # 4. View 2 的截取（带未来上下文）
        left_offset = offsets + crop_left
        length2 = crop_eright - crop_left
        view_b = take_per_row(x, left_offset, length2)
        
        # 5. 送入具有随机掩码(Masking)的卷积网络进行编码
        z1_full = self.encoder(view_a, mask='binomial')
        z2_full = self.encoder(view_b, mask='binomial')
        
        # 6. 【核心】截断上下文中多余的部分，强制剩下极度对齐的 crop_l 核心区
        z1 = z1_full[:, -crop_l:]  # View 1 取尾部
        z2 = z2_full[:, :crop_l]   # View 2 取头部
        
        return hierarchical_contrastive_loss(z1, z2, temporal_unit=temporal_unit)
