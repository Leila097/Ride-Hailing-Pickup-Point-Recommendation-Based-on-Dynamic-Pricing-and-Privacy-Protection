from __future__ import annotations

"""model.py

定义第一版最小可运行的 `TimesNet + GATv2` 预测模型。

整体思路是：
1. 用 TimesNet 风格的时间模块提取每个锚点的时间模式；
2. 把静态特征与时间表示融合；
3. 在锚点图上做图注意力传播；
4. 在共享主干上同时输出 `demand` 和 `eta` 两个任务。

说明：
- 如果环境中安装了 `torch_geometric`，优先使用 `GATv2Conv`；
- 如果没有安装，则自动回退到纯 PyTorch 的简化图注意力实现。
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATv2Conv  # type: ignore
    HAS_PYG = True
except Exception:
    GATv2Conv = None
    HAS_PYG = False


@dataclass
class ModelConfig:
    """模型超参数配置。

    主要控制：
    - 动态特征和静态特征的输入维度；
    - 隐藏层维度；
    - 图注意力头数；
    - dropout 比例；
    - 预测步长 horizon。
    """

    dynamic_input_dim: int
    static_input_dim: int
    hidden_dim: int = 64
    timesnet_dim: int = 64
    num_periods: int = 3
    gat_heads: int = 2
    dropout: float = 0.1
    horizon: int = 1
    output_tasks: tuple[str, ...] = ("demand", "eta", "supply")
    # 兼容 Windows 上偶发的底层崩溃：默认保持原逻辑（使用 FFT 选周期），
    # 仅提供一个“可选开关”用于排查问题。
    use_fft_periods: bool = True
    fixed_periods: tuple[int, ...] = (24, 48, 96)


class InceptionTemporalBlock(nn.Module):
    """一个简化版的多尺度时间卷积块。

    这里使用 1x1、3x3、5x5 三种卷积核并行提取特征，
    目的是在二维周期表示空间中同时捕捉不同尺度的时序模式。

    它相当于 TimesNet 内部的一个基础特征提取单元。
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.k1 = nn.Conv2d(channels, channels, kernel_size=(1, 1), padding=(0, 0))
        self.k3 = nn.Conv2d(channels, channels, kernel_size=(3, 3), padding=(1, 1))
        self.k5 = nn.Conv2d(channels, channels, kernel_size=(5, 5), padding=(2, 2))
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对输入的二维周期表示做多尺度卷积并输出增强后的时序特征。"""
        out = (self.k1(x) + self.k3(x) + self.k5(x)) / 3.0
        out = self.norm(out)
        return F.gelu(out)


class TimesBlock(nn.Module):
    """ TimesNet block。

    核心思路：
    1. 用 FFT 从序列里找出主周期；
    2. 按周期把 1D 时间序列重排成 2D 表示；
    3. 用 Inception 风格卷积提取周期模式；
    4. 再还原回原始时间顺序，并做残差连接。

    输入形状：
    - `[B, L, N, D]`

    输出形状：
    - `[B, L, N, D]`
    """

    def __init__(
        self,
        d_model: int,
        top_k: int = 3,
        use_fft_periods: bool = True,
        fixed_periods: tuple[int, ...] = (24, 48, 96),
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.top_k = top_k
        self.use_fft_periods = use_fft_periods
        self.fixed_periods = fixed_periods
        self.inception = InceptionTemporalBlock(d_model)
        self.proj = nn.Linear(d_model, d_model)

    def _select_periods(self, x: torch.Tensor) -> torch.Tensor:
        """使用 FFT 从输入序列中选出若干个主要周期。

        返回的是周期长度列表，后续会据此把序列重排成二维结构。
        """
        _, seq_len, _, _ = x.shape

        # 可选排查：当禁用 FFT 时，使用固定周期列表。
        if not self.use_fft_periods:
            periods = [p for p in self.fixed_periods if isinstance(p, int) and p >= 2]
            if not periods:
                periods = [max(2, seq_len // 2)]
            periods = [max(2, min(seq_len, int(p))) for p in periods]
            return torch.tensor(periods, device=x.device, dtype=torch.long)

        # 默认逻辑：FFT 自动找周期。
        bsz = x.shape[0]
        xf = torch.fft.rfft(x.reshape(bsz, seq_len, -1), dim=1)
        freq = xf.abs().mean(dim=0).mean(dim=-1)
        if freq.numel() > 0:
            freq[0] = 0
        k = min(self.top_k, max(1, int(freq.shape[0]) - 1))
        _, top_idx = torch.topk(freq, k=k)

        periods: list[int] = []
        for idx in top_idx:
            idx_int = int(idx.item())
            if idx_int <= 0:
                periods.append(max(2, seq_len // 2))
            else:
                periods.append(max(2, min(seq_len, seq_len // idx_int)))
        if not periods:
            periods = [max(2, seq_len // 2)]
        return torch.tensor(periods, device=x.device, dtype=torch.long)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行一次 TimesNet 风格的时间特征提取。"""
        bsz, seq_len, num_nodes, dim = x.shape
        periods = self._select_periods(x)
        outputs = []
        # 为了控制 CPU 卷积峰值内存，按 (B*N) 维度分块做 inception 卷积。
        # 这不改变数学结果，只是把一次大 conv2d 拆成多次小 conv2d。
        max_conv_batch = 2048

        for period in periods.tolist():
            if period <= 0:
                continue
            pad_len = (period - (seq_len % period)) % period
            if pad_len > 0:
                pad = torch.zeros(bsz, pad_len, num_nodes, dim, device=x.device, dtype=x.dtype)
                padded = torch.cat([x, pad], dim=1)
            else:
                padded = x

            padded_len = padded.shape[1]

            # [B, L, N, D] -> [B, L//P, P, N, D]
            reshaped = padded.view(bsz, padded_len // period, period, num_nodes, dim)

            # 调整为 2D 卷积易处理的形式。
            reshaped = reshaped.permute(0, 3, 4, 1, 2).contiguous()
            reshaped = reshaped.view(bsz * num_nodes, dim, padded_len // period, period)

            if reshaped.shape[0] <= max_conv_batch:
                out = self.inception(reshaped)
            else:
                chunks = []
                for start in range(0, reshaped.shape[0], max_conv_batch):
                    chunks.append(self.inception(reshaped[start : start + max_conv_batch]))
                out = torch.cat(chunks, dim=0)
            out = out.view(bsz, num_nodes, dim, padded_len // period, period)
            out = out.permute(0, 3, 4, 1, 2).contiguous().view(bsz, padded_len, num_nodes, dim)
            outputs.append(out[:, :seq_len])

        if not outputs:
            return x
        out = torch.stack(outputs, dim=0).mean(dim=0)
        return self.proj(out) + x


class TimesNetEncoder(nn.Module):
    """时间编码器。

    先把原始动态特征映射到隐藏维度，再串联两个 TimesBlock，
    用来提取每个锚点自己的时间变化规律。
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        dropout: float = 0.1,
        use_fft_periods: bool = True,
        fixed_periods: tuple[int, ...] = (24, 48, 96),
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.block1 = TimesBlock(
            d_model=d_model,
            top_k=3,
            use_fft_periods=use_fft_periods,
            fixed_periods=fixed_periods,
        )
        self.block2 = TimesBlock(
            d_model=d_model,
            top_k=3,
            use_fft_periods=use_fft_periods,
            fixed_periods=fixed_periods,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输出与输入时间长度一致的时间表示。"""
        out = self.input_proj(x)
        out = self.block1(out)
        out = self.block2(out)
        return self.dropout(out)


class SimpleGraphAttention(nn.Module):
    """纯 PyTorch 的简化图注意力层。

    当环境里没有 `torch_geometric` 时，用它来代替 `GATv2Conv`。
    它不是完全等价实现，但足够支撑第一版模型跑通。
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.src_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.dst_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.msg_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Linear(out_dim * 2, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """根据 `edge_index` 对节点特征做一次邻居注意力聚合。"""
        src, dst = edge_index
        src_h = self.src_proj(x[src])
        dst_h = self.dst_proj(x[dst])
        alpha = self.attn(torch.cat([src_h, dst_h], dim=-1)).squeeze(-1)
        alpha = F.leaky_relu(alpha, negative_slope=0.2)
        alpha = torch.exp(alpha - alpha.max())

        denom = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        denom.index_add_(0, dst, alpha)
        norm_alpha = alpha / (denom[dst] + 1e-8)
        messages = self.msg_proj(x[src]) * norm_alpha.unsqueeze(-1)

        out = torch.zeros(x.size(0), messages.size(-1), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, messages)
        return self.dropout(out)


class SpatialGATBlock(nn.Module):
    """空间图编码块。

    作用是把每个锚点的节点表示与邻居做信息交互，
    从而显式建模空间依赖关系。
    """

    def __init__(self, in_dim: int, hidden_dim: int, heads: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        if HAS_PYG:
            self.layer = GATv2Conv(in_dim, hidden_dim, heads=heads, dropout=dropout, concat=False)
        else:
            self.layer = SimpleGraphAttention(in_dim, hidden_dim, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """执行一次空间图传播并做归一化。"""
        out = self.layer(x, edge_index)
        return self.norm(F.gelu(out))


class TimesGATv2ForecastModel(nn.Module):
    """完整的时间-空间预测模型。

    前向流程：
    1. `x_dyn` 先经过时间编码器，得到每个锚点的时间表示；
    2. `x_static` 映射到同一隐藏空间；
    3. 两者拼接后融合成节点表征；
    4. 经过两层图注意力模块传播空间信息；
    5. 最后由多任务预测头同时输出未来 `horizon` 步的 `demand/eta`。

    输入：
    - `x_dyn`: `[B, L, N, C_dyn]`
    - `x_static`: `[N, C_static]`
    - `edge_index`: `[2, E]`

    输出：
    - `{"demand": [B, horizon, N], "eta": [B, horizon, N]}`
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.temporal_encoder = TimesNetEncoder(
            cfg.dynamic_input_dim,
            cfg.timesnet_dim,
            cfg.dropout,
            use_fft_periods=cfg.use_fft_periods,
            fixed_periods=cfg.fixed_periods,
        )
        self.static_proj = nn.Linear(cfg.static_input_dim, cfg.hidden_dim)
        self.fusion_proj = nn.Linear(cfg.timesnet_dim + cfg.hidden_dim, cfg.hidden_dim)
        self.gat1 = SpatialGATBlock(cfg.hidden_dim, cfg.hidden_dim, heads=cfg.gat_heads, dropout=cfg.dropout)
        self.gat2 = SpatialGATBlock(cfg.hidden_dim, cfg.hidden_dim, heads=cfg.gat_heads, dropout=cfg.dropout)
        self.heads = nn.ModuleDict({
            task: nn.Sequential(
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.hidden_dim, cfg.horizon),
            )
            for task in cfg.output_tasks
        })

    def forward(self, x_dyn: torch.Tensor, x_static: torch.Tensor, edge_index: torch.Tensor) -> dict[str, torch.Tensor]:
        """执行整条预测链路，输出未来若干步的多任务预测值。"""
        bsz = x_dyn.shape[0]
        temporal_repr = self.temporal_encoder(x_dyn)

        # 这里只取最后一个时间位置的时间表示，作为当前时刻的节点状态。
        temporal_repr = temporal_repr[:, -1, :, :]

        # x_static 既支持 [N, C_static]（常量静态特征），也支持 DataLoader 拼 batch 后的 [B, N, C_static]。
        if x_static.dim() == 2:
            static_repr = self.static_proj(x_static).unsqueeze(0).expand(bsz, -1, -1)
        elif x_static.dim() == 3:
            if x_static.shape[0] != bsz:
                raise ValueError(f"x_static batch 维度不匹配: x_static.shape={tuple(x_static.shape)} bsz={bsz}")
            static_repr = self.static_proj(x_static)
        else:
            raise ValueError(f"x_static 维度错误，期望 2D 或 3D，实际 shape={tuple(x_static.shape)}")
        fused = self.fusion_proj(torch.cat([temporal_repr, static_repr], dim=-1))

        task_outputs = {task: [] for task in self.cfg.output_tasks}
        for batch_idx in range(bsz):
            node_feat = fused[batch_idx]
            node_feat = self.gat1(node_feat, edge_index) + node_feat
            node_feat = self.gat2(node_feat, edge_index) + node_feat
            for task, head in self.heads.items():
                pred = head(node_feat)
                task_outputs[task].append(pred.transpose(0, 1))

        return {
            task: torch.stack(outputs, dim=0)
            for task, outputs in task_outputs.items()
        }