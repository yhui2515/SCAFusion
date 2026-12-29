"""SCAFusion：可见光-红外图像融合网络（低层高频细节经门控注入，不依赖光照假设）。"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. 主网络


class DetailInjectGate(nn.Module):
    """细节注入门控：以低层细节显著性为条件，逐通道控制高频残差注入强度（初始化近全通以稳定训练）。"""

    def __init__(self, dim, hidden=32, init_bias=2.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
            nn.Sigmoid(),
        )
        # 末层不能零初始化：零初始化下 dL/dh = W2^T·… 恒为 0，第一层收不到任何梯度，
        # 门控退化成逐通道常数（实测跨图像 std 2e-4，跨通道 std 0.05）。
        nn.init.normal_(self.mlp[2].weight, std=0.1)
        nn.init.constant_(self.mlp[2].bias, init_bias)
        # detail_cue 是对数域中心化用的可学习仿射：原始量纲约 0.07，
        # 直接送入线性层时无法区分"细节丰富/匮乏"，跨数据集的范围也不一致。
        self.cue_center = nn.Parameter(torch.tensor([-2.7]))
        self.cue_gain = nn.Parameter(torch.ones(1))

    def forward(self, detail_cue):
        # detail_cue: (B,1) -> (B,dim,1,1)
        cue = (torch.log(detail_cue.clamp(min=1e-4)) -
               self.cue_center) * self.cue_gain
        g = self.mlp(cue)
        return g.unsqueeze(-1).unsqueeze(-1)


class OutputCalibrator(nn.Module):
    """
    输出标定：把网络输出的强度场按逐图分位映射到 8bit 显示范围。
    """

    def __init__(self, q_low: float = 0.01, q_high: float = 0.99):
        super().__init__()
        self.q_low = q_low
        self.q_high = q_high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[0] == 0:
            return x

        # 分位统计在 fp32 上做：fp16 下排序与插值都不稳定
        dtype = x.dtype
        outs = []
        for img in x.float():
            flat = img.flatten()
            # torch.quantile 对元素数有上限，超大图按步长抽样后再取分位
            limit = 1 << 24
            if flat.numel() > limit:
                flat = flat[::flat.numel() // limit + 1]
            q = torch.tensor([self.q_low, self.q_high],
                             device=img.device, dtype=img.dtype)
            lo, hi = torch.quantile(flat, q)
            lo, hi = lo.detach(), hi.detach()
            outs.append(
                ((img - lo) / (hi - lo).clamp(min=1e-6)).clamp(0.0, 1.0))
        return torch.stack(outs).to(dtype)


class SCAFusion(nn.Module):
    def __init__(self,
                 hiera_dims=None,
                 dims=[64, 128, 320, 448],
                 decoder_blocks=[4, 3, 2, 2],
                 clip_dim=768):
        super().__init__()
        if hiera_dims is None:
            hiera_dims = [256, 256, 256, 256]
        self.dims = dims
        # 输出标定默认开启（推理用）；训练时由 Trainer 主动关闭，让损失监督未标定的强度场
        self.use_calibrator = True

        # 编码阶段：Hiera + Adapter
        self.adapters_ir1 = Adapter(hiera_dims[0], dims[0])
        self.adapters_ir2 = Adapter(hiera_dims[1], dims[1])
        self.adapters_ir3 = Adapter(hiera_dims[2], dims[2])
        self.adapters_ir4 = Adapter(hiera_dims[3], dims[3])

        self.adapters_y1 = Adapter(hiera_dims[0], dims[0])
        self.adapters_y2 = Adapter(hiera_dims[1], dims[1])
        self.adapters_y3 = Adapter(hiera_dims[2], dims[2])
        self.adapters_y4 = Adapter(hiera_dims[3], dims[3])

        # 低层高频细节注入（显著性门控）
        self.fusion0 = nn.Sequential(nn.Conv2d(3, dims[0], 1),
                                     WithBias_LayerNorm2d(dims[0]),
                                     nn.GELU())
        self.shallow_gate = DetailInjectGate(dims[0])

        # 全分辨率跳跃连接（高频细节直通通路）
        self.shallow_skip = nn.Sequential(
            nn.Conv2d(3, dims[0], 3, padding=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(dims[0], dims[0], 3, padding=1, bias=False),
        )
        self.skip_gate = DetailInjectGate(dims[0])

        # 多尺度融合
        self.fusion1 = nn.Conv2d(dims[0] * 2, dims[0], 1)
        self.fusion2 = nn.Conv2d(dims[1] * 2, dims[1], 1)
        self.fusion3 = CrossModalInteraction(dims[2])

        # 瓶颈层
        self.hfdsf = HFDSF(dims[3], clip_dim)
        self.spatial_focus = SpatialSelfAttention(dims[3], num_heads=8)

        # 解码器
        self.decoder1 = DecoderStage(
            dims[3], dims[2], decoder_blocks[0], use_attention=True, clip_dim=clip_dim)
        self.decoder2 = DecoderStage(
            dims[2], dims[1], decoder_blocks[1], use_attention=True, clip_dim=clip_dim)
        self.decoder3 = DecoderStage(
            dims[1], dims[0], decoder_blocks[2], use_attention=False, clip_dim=clip_dim)
        self.decoder_out = DecoderStage(
            dims[0], dims[0], decoder_blocks[3], use_attention=False, clip_dim=None, num_heads=4)

        # 输出
        self.out_proj = nn.Conv2d(dims[0], 3, 3, padding=1)
        self.calibrator = OutputCalibrator()

    @staticmethod
    def estimate_detail_cue(vi):
        """低层细节显著性：局部高频能量 -> (B,1)，细节越丰富值越大。"""
        lum = vi.mean(dim=1, keepdim=True)
        low = F.avg_pool2d(lum, kernel_size=3, stride=1, padding=1)
        detail = (lum - low).abs().mean(dim=(2, 3), keepdim=True)
        return torch.sqrt(detail.clamp(min=1e-6)).squeeze(-1).squeeze(-1)

    @staticmethod
    def _detail_preserve_filter(vi, detail_cue, max_suppress=0.6):
        """保留全部低频，高频仅轻度抑制（最多 15%）以保证细节直通通路不被掐断。"""
        low = F.avg_pool2d(vi, kernel_size=3, stride=1, padding=1)
        high = vi - low
        alpha = ((1.0 - detail_cue) * max_suppress).view(-1, 1, 1, 1)
        return low + high * (1.0 - 0.25 * alpha)

    def forward(self, vi, ir, sam_y, sam_ir, clip_feats):
        detail_cue = self.estimate_detail_cue(vi)                  # (B,1)

        # 特征编码
        f_y1, f_ir1 = self.adapters_y1(sam_y[0]), self.adapters_ir1(sam_ir[0])
        f_y2, f_ir2 = self.adapters_y2(sam_y[1]), self.adapters_ir2(sam_ir[1])
        f_y3, f_ir3 = self.adapters_y3(sam_y[2]), self.adapters_ir3(sam_ir[2])
        f_y4, f_ir4 = self.adapters_y4(sam_y[3]), self.adapters_ir4(sam_ir[3])

        # 低层高频细节注入（门控）
        if vi.shape[-2:] != f_y1.shape[-2:]:
            vi_resized = F.interpolate(
                vi, size=f_y1.shape[-2:], mode='bilinear', align_corners=False)
        else:
            vi_resized = vi
        vi_detail = self._detail_preserve_filter(
            vi_resized, detail_cue, max_suppress=0.6)
        f_vi_shallow = self.fusion0(vi_detail)
        f_y1 = f_y1 + self.shallow_gate(detail_cue) * f_vi_shallow

        # 多尺度融合
        fused1 = self.fusion1(torch.cat([f_y1, f_ir1], dim=1))
        fused2 = self.fusion2(torch.cat([f_y2, f_ir2], dim=1))
        fused3 = self.fusion3(f_y3, f_ir3)

        # 瓶颈层：细节条件频率路由
        bottle = self.hfdsf(f_ir4, f_y4, clip_feats, detail_cue)
        bottle = self.spatial_focus(bottle)

        if clip_feats.dim() == 2:
            clip_feats = clip_feats.unsqueeze(-1).unsqueeze(-1)

        # 解码：细节条件语义调制
        fused = self.decoder1(bottle, fused3, clip_feats, detail_cue)
        fused = self.decoder2(fused, fused2, clip_feats, detail_cue)
        fused = self.decoder3(fused, fused1, clip_feats, detail_cue)

        # 全分辨率重建：细节门控跳跃连接（直通高频通路）
        shallow_feat = self.shallow_skip(
            self._detail_preserve_filter(vi, detail_cue, max_suppress=0.4))
        shallow_feat = self.skip_gate(detail_cue) * shallow_feat
        fused = self.decoder_out(fused, shallow_feat, None)
        fused = self.out_proj(fused)

        if self.use_calibrator:
            fused = self.calibrator(fused)
        return fused


# 2. 编码 / 交互


class Adapter(nn.Module):
    """Hiera 特征适配：上采样 + 投影 + 深度卷积。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = Upsample(in_channels, in_channels)
        self.proj = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.norm = WithBias_LayerNorm2d(out_channels)
        self.dwconv = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, groups=out_channels, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.proj(self.up(x))
        x = self.norm(x)
        x = self.dwconv(x)
        x = self.act(x)
        return x


class CrossModalInteraction(nn.Module):
    """跨模态交互：双向门控 + 通道注意力。"""

    def __init__(self, dim):
        super().__init__()
        self.gate_ir = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Sigmoid()
        )
        self.gate_y = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Sigmoid()
        )
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 2, dim // 4, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim * 2, 1, bias=False),
            nn.Sigmoid()
        )
        self.fuse_proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            WithBias_LayerNorm2d(dim)
        )

    def forward(self, f_y, f_ir):
        f_y_gated = f_y * self.gate_ir(f_ir)
        f_ir_gated = f_ir * self.gate_y(f_y)
        f_cat = torch.cat([f_y_gated, f_ir_gated], dim=1)
        ch_w = self.channel_attn(f_cat)
        f_cat = f_cat * ch_w
        return self.fuse_proj(f_cat)


class SpatialSelfAttention(nn.Module):
    """全局空间自注意力（残差形式）。"""

    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = 1.0 / math.sqrt(dim // num_heads)
        self.norm = WithBias_LayerNorm2d(dim)
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        norm_x = self.norm(x)
        qkv = self.qkv(norm_x)
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(B, self.num_heads, C // self.num_heads,
                      H * W).permute(0, 1, 3, 2)
        k = k.reshape(B, self.num_heads, C // self.num_heads, H * W)
        v = v.reshape(B, self.num_heads, C // self.num_heads,
                      H * W).permute(0, 1, 3, 2)
        attn = (q @ k) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        out = self.proj(out)
        return x + out


# 3. 瓶颈融合（HFDSF）


class LearnableFreqSplit(nn.Module):
    """可学习频率分解：低通核深度可分离且可学习，高通为重构残差。"""

    def __init__(self, c, kernel_size=5):
        super().__init__()
        self.lowpass = nn.Conv2d(
            c, c, kernel_size, padding=kernel_size // 2,
            groups=c, bias=False
        )
        with torch.no_grad():
            coords = torch.arange(kernel_size).float() - kernel_size // 2
            x, y = torch.meshgrid(coords, coords, indexing='ij')
            r2 = x ** 2 + y ** 2
            g = torch.exp(-r2 / 2.0)
            g = g / g.sum()
            self.lowpass.weight.copy_(
                g.view(1, 1, kernel_size, kernel_size).repeat(c, 1, 1, 1)
            )

    def forward(self, x):
        f_low = self.lowpass(x)
        f_high = x - f_low
        return f_low, f_high


class CrossMDTA(nn.Module):
    """跨模态多头注意力：Query 来自 x，Key/Value 来自 context。"""

    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.dim_head = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.dim_head)
        self.q_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.kv_proj = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.dwconv_q = nn.Conv2d(
            dim, dim, 3, padding=1, groups=dim, bias=False)
        self.dwconv_k = nn.Conv2d(
            dim, dim, 3, padding=1, groups=dim, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x, context):
        B, C, H, W = x.shape
        q = self.dwconv_q(self.q_proj(x))
        kv = self.kv_proj(context)
        k, v = kv.chunk(2, dim=1)
        k = self.dwconv_k(k)
        q = q.view(B, self.num_heads, self.dim_head, H, W)
        q = q.permute(0, 1, 3, 4, 2).contiguous().view(
            B, self.num_heads, H * W, self.dim_head)
        k = k.view(B, self.num_heads, self.dim_head, H, W)
        k = k.permute(0, 1, 3, 4, 2).contiguous().view(
            B, self.num_heads, H * W, self.dim_head)
        v = v.view(B, self.num_heads, self.dim_head, H, W)
        v = v.permute(0, 1, 3, 4, 2).contiguous().view(
            B, self.num_heads, H * W, self.dim_head)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.view(B, self.num_heads, H, W, self.dim_head)
        out = out.permute(0, 1, 4, 2, 3).contiguous().view(B, C, H, W)
        out = self.proj(out)
        return out


class StructureAlign(nn.Module):
    """结构空间对齐：低频双向交叉注意力 + 独立 FFN 精炼。"""

    def __init__(self, dim, num_heads=8, ffn_expansion=2):
        super().__init__()
        self.norm_ir = WithBias_LayerNorm2d(dim)
        self.norm_vis = WithBias_LayerNorm2d(dim)
        self.cross_ir2vis = CrossMDTA(dim, num_heads)
        self.cross_vis2ir = CrossMDTA(dim, num_heads)
        self.ffn_ir = FFN(dim, ffn_expansion)
        self.ffn_vis = FFN(dim, ffn_expansion)
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            WithBias_LayerNorm2d(dim)
        )

    def forward(self, s_ir, s_vis):
        s_ir_n = self.norm_ir(s_ir)
        s_vis_n = self.norm_vis(s_vis)
        out_ir = s_ir + self.cross_ir2vis(s_ir_n, s_vis_n)
        out_vis = s_vis + self.cross_vis2ir(s_vis_n, s_ir_n)
        out_ir = out_ir + self.ffn_ir(out_ir)
        out_vis = out_vis + self.ffn_vis(out_vis)
        return self.fuse(torch.cat([out_ir, out_vis], dim=1))


class DirectionalDetailFusion(nn.Module):
    """方向感知细节融合：3 个方向可学习核 + 通道级非互斥加权。"""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.dir_kernels = nn.Parameter(
            torch.randn(3, c, 1, 3, 3), requires_grad=True
        )
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c * 2, c // 4, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(c // 4, c * 2, 1, bias=False),
            nn.Sigmoid()
        )
        self.fuse_proj = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            WithBias_LayerNorm2d(c)
        )

    def forward(self, d_ir, d_vis):
        fused = []
        for i in range(3):
            di = F.conv2d(d_ir, self.dir_kernels[i], groups=self.c, padding=1)
            dv = F.conv2d(d_vis, self.dir_kernels[i], groups=self.c, padding=1)
            cat = torch.cat([di, dv], dim=1)
            w = self.channel_attn(cat)
            w_ir, w_vis = w.chunk(2, dim=1)
            fused.append(w_ir * di + w_vis * dv)
        out = sum(fused)
        return self.fuse_proj(out)


class SemanticFreqRouter(nn.Module):
    """CLIP 语义 + 低层细节显著性 -> 4 路频率-模态权重。"""

    def __init__(self, clip_dim=768):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(clip_dim + 1, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            # [ir_low, ir_high, vis_low, vis_high]
            nn.Linear(256, 4),
        )

    def forward(self, f_clip, detail_cue=None):
        if f_clip.dim() == 4:
            f_clip = F.adaptive_avg_pool2d(f_clip, 1).squeeze(-1).squeeze(-1)
        if detail_cue is None:
            detail_cue = torch.full(
                (f_clip.shape[0], 1), 0.5, device=f_clip.device, dtype=f_clip.dtype)
        f = torch.cat([f_clip, detail_cue.to(f_clip.dtype)], dim=1)
        w = self.mlp(f)
        return F.softmax(w, dim=-1)


class HFDSF(nn.Module):
    """高频细节选择融合：频率分解 + 结构对齐 + 细节融合 + 语义路由。"""

    def __init__(self, c, clip_dim=768, num_heads=8, ffn_expansion=2):
        super().__init__()
        self.c = c
        self.freq_ir = LearnableFreqSplit(c)
        self.freq_vis = LearnableFreqSplit(c)
        self.struct_align = StructureAlign(c, num_heads, ffn_expansion)
        self.detail_fusion = DirectionalDetailFusion(c)
        self.semantic_router = SemanticFreqRouter(clip_dim)
        self.semantic_baseline = nn.Sequential(
            nn.Conv2d(c * 2 + clip_dim, c, 1, bias=False),
            WithBias_LayerNorm2d(c),
            nn.GELU()
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            WithBias_LayerNorm2d(c),
            nn.GELU()
        )

    def forward(self, f_ir, f_y, f_clip, detail_cue=None):
        # CLIP 网格与 Hiera 瓶颈分辨率不一定相等（如 CLIP 固定 256 输入时），对齐后再拼接
        if f_clip.shape[-2:] != f_ir.shape[-2:]:
            f_clip = F.interpolate(
                f_clip, size=f_ir.shape[-2:], mode='bilinear', align_corners=False)

        # 前置频率分解（物理一致性）
        s_ir, d_ir = self.freq_ir(f_ir)
        s_vis, d_vis = self.freq_vis(f_y)

        # 双空间并行交互
        s_fused = self.struct_align(s_ir, s_vis)
        d_fused = self.detail_fusion(d_ir, d_vis)

        # 语义 + 低层细节条件频率路由
        w = self.semantic_router(f_clip, detail_cue).view(-1, 4, 1, 1, 1)
        w_ir_l, w_ir_h, w_vis_l, w_vis_h = w[:, 0], w[:, 1], w[:, 2], w[:, 3]

        s_out = s_fused + w_ir_l * s_ir + w_vis_l * s_vis
        d_out = d_fused + w_ir_h * d_ir + w_vis_h * d_vis
        f_base = s_out + d_out

        f_baseline = self.semantic_baseline(
            torch.cat([f_ir, f_y, f_clip], dim=1))
        return self.out_proj(f_base) + f_baseline


# 4. 解码器


class SemanticModulation(nn.Module):
    """语义调制：CLIP 语义 + 低层细节显著性双条件生成 gamma / beta。"""

    def __init__(self, dim, clip_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(clip_dim + 1, dim, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim * 2, 3, padding=1, bias=False)
        )
        self.norm = WithBias_LayerNorm2d(dim)

    def forward(self, x, clip_feat, detail_cue=None):
        if clip_feat.shape[-2:] != x.shape[-2:]:
            clip_feat = F.interpolate(
                clip_feat, size=x.shape[-2:], mode='bilinear', align_corners=False)
        if detail_cue is None:
            detail_cue = torch.full(
                (x.shape[0], 1), 0.5, device=x.device, dtype=x.dtype)
        detail_map = detail_cue.view(-1, 1, 1, 1).expand(
            -1, 1, x.shape[-2], x.shape[-1]).to(x.dtype)
        clip_feat = torch.cat([clip_feat, detail_map], dim=1)
        params = self.mlp(clip_feat)
        gamma, beta = params.chunk(2, dim=1)
        return self.norm(x) * (1 + gamma) + beta


class DecoderStage(nn.Module):
    """解码阶段：上采样 + 跳接融合 + 语义调制 + 特征块堆叠。"""

    def __init__(self, in_dim, out_dim, num_blocks, use_attention=True, clip_dim=None, num_heads=8):
        super().__init__()
        self.up = Upsample(in_dim, out_dim)
        self.conv = nn.Conv2d(out_dim * 2, out_dim, 1, 1)
        self.block_dim = out_dim
        self.num_heads = num_heads
        self.sem_mod = SemanticModulation(
            out_dim, clip_dim) if clip_dim is not None else None
        if use_attention:
            self.blocks = nn.Sequential(
                *[TransformerBlock(self.block_dim, self.num_heads) for _ in range(num_blocks)])
        else:
            self.blocks = nn.Sequential(
                *[ConvNeXtBlock2D(self.block_dim) for _ in range(num_blocks)])

    def forward(self, x, skip, clip_feat=None, detail_cue=None):
        x_up = self.up(x)
        if skip is not None:
            x_up = torch.cat([x_up, skip], dim=1)
            x_up = self.conv(x_up)
        if self.sem_mod is not None and clip_feat is not None:
            x_up = self.sem_mod(x_up, clip_feat, detail_cue)
        return self.blocks(x_up)


# 5. 基础算子


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=8, ffn_expansion_factor=2):
        super().__init__()
        self.norm1 = WithBias_LayerNorm2d(dim)
        self.attn = MDTA(dim, num_heads)
        self.norm2 = WithBias_LayerNorm2d(dim)
        self.ffn = FFN(dim, ffn_expansion_factor)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MDTA(nn.Module):
    """多头转置注意力（带深度卷积增强的 Q/K）。"""

    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.dim_head = dim // num_heads
        assert self.dim_head * num_heads == dim, "dim 必须能被 num_heads 整除"
        self.scale = 1.0 / math.sqrt(self.dim_head)
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.dwconv_q = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.dwconv_k = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)
        q = self.dwconv_q(q)
        k = self.dwconv_k(k)
        N = H * W
        q = q.view(B, self.num_heads, self.dim_head, N)
        k = k.view(B, self.num_heads, self.dim_head, N)
        v = v.view(B, self.num_heads, self.dim_head, N)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v
        return out.reshape(B, C, H, W)


class FFN(nn.Module):
    def __init__(self, dim, expansion_factor=2):
        super().__init__()
        hidden_dim = int(dim * expansion_factor)
        self.fc1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        return self.fc2(x)


class ConvNeXtBlock2D(nn.Module):
    def __init__(self, dim, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = WithBias_LayerNorm2d(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(
            layer_scale_init_value * torch.ones(dim),
            requires_grad=True
        ) if layer_scale_init_value > 0 else None

    def forward(self, x):
        identity = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        return identity + x


class WithBias_LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x):
        mu = x.mean(dim=(2, 3), keepdim=True)
        sigma = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + self.eps) * self.weight + self.bias


class Upsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, 1, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch * 4, 3, 1, 1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.conv(x)


#


class AdaptiveColorScale(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, dim, 3, padding=1, bias=False),
            WithBias_LayerNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, 1, 3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, vi_y, fused_y):
        x = torch.cat([vi_y, fused_y], dim=1)
        return self.net(x) * 2.0


class BottleNeckFusion(nn.Module):
    """早期瓶颈融合设计，现由 HFDSF 取代。"""

    def __init__(self, c, clip_dim=768, num_heads=8, ffn_expansion=2):
        super().__init__()
        self.cross_fusion = nn.Sequential(
            nn.Conv2d(c * 2 + clip_dim, c, kernel_size=1, bias=False),
            WithBias_LayerNorm2d(c),
            nn.GELU()
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(clip_dim, c, kernel_size=3, padding=1, bias=False),
            WithBias_LayerNorm2d(c),
            nn.GELU(),
            nn.Conv2d(c, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        self.freq = FrequencySplit(c)
        self.freq_weight = nn.Parameter(torch.ones(2) * 0.5)
        self.modal_fusion = nn.Sequential(
            nn.Conv2d(c * 2, c, kernel_size=1, bias=False), WithBias_LayerNorm2d(c))
        self.transformer = TransformerBlock(
            dim=c, num_heads=num_heads, ffn_expansion_factor=ffn_expansion)
        self.output_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
            WithBias_LayerNorm2d(c),
            nn.GELU()
        )

    def forward(self, f_ir, f_y, f_clip):
        f_cat = torch.cat([f_ir, f_y, f_clip], dim=1)
        f_fused = self.cross_fusion(f_cat)
        gate = self.spatial_gate(f_clip)
        f_ir_gated = f_ir * gate
        f_y_gated = f_y * (1 - gate)
        f_modal = torch.cat([f_ir_gated, f_y_gated], dim=1)
        f_modal_weighted = self.modal_fusion(f_modal)
        f_low, f_high = self.freq(f_modal_weighted)
        alpha, beta = torch.softmax(self.freq_weight, dim=0)
        f_freq = alpha * f_low + beta * f_high + f_modal_weighted
        f_trans = self.transformer(f_freq)
        return self.output_proj(f_trans) + f_fused


class FrequencySplit(nn.Module):
    def __init__(self, c, kernel_size=5, sigma=1.5):
        super().__init__()
        coords = torch.arange(kernel_size).float() - kernel_size // 2
        x, y = torch.meshgrid(coords, coords, indexing='ij')
        r2 = x ** 2 + y ** 2
        g = torch.exp(-r2 / (2 * sigma ** 2))
        kernel = g / g.sum()
        kernel = kernel.view(1, 1, kernel_size, kernel_size)
        kernel = kernel.repeat(c, 1, 1, 1)
        self.register_buffer('weight', kernel)
        self.c = c
        self.padding = kernel_size // 2

    def forward(self, x):
        f_low = F.conv2d(x, self.weight, groups=self.c, padding=self.padding)
        f_high = x - f_low
        return f_low, f_high


class BiasFree_LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x):
        rms = torch.sqrt((x ** 2).mean(dim=(2, 3), keepdim=True) + self.eps)
        return x / rms * self.weight


class Downsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.blur = nn.AvgPool2d(3, 1, 1)
        self.conv = nn.Conv2d(in_ch, out_ch, 3, 2, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(self.blur(x))))
