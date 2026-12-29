import torch
import torch.nn as nn
from sam2.build_sam import build_sam2


class SAM2HieraEncoder(nn.Module):
    def __init__(self,
                 ckpt_path,
                 freeze=True,
                 device="cuda",
                 image_size=256,
                 use_fpn=True):
        super().__init__()
        sam2_model = build_sam2(
            config_file="configs/sam2.1/sam2.1_hiera_b+.yaml",
            ckpt_path=ckpt_path,
            device=device,
            apply_postprocessing=False
        )
        self.trunk = sam2_model.image_encoder.trunk
        self.neck = sam2_model.image_encoder.neck
        self.image_size = image_size
        self.use_fpn = use_fpn

        if freeze:
            for param in self.trunk.parameters():
                param.requires_grad = False
            self.trunk.eval()
            if use_fpn:
                for param in self.neck.parameters():
                    param.requires_neck = False
                self.neck.eval()

        # 获取 stage 结束索引（Hiera B+ [2, 5, 8, 11]）
        self.stage_ends = self.trunk.stage_ends

        # 预先计算 FPN 输出通道（用于外部查询）
        with torch.no_grad():
            dummy = torch.randn(1, 3, image_size, image_size).to(device)
            feats = self.forward(dummy)
            self._output_channels = [f.shape[1] for f in feats]

    def forward(self, x):
        # x: [B, 1, 256, 256]
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)  # [B, 3, 256, 256]

        # Patch Embed + 位置编码
        x = self.trunk.patch_embed(x)  # [B, H/4, W/4, C]
        x = x + self.trunk._get_pos_embed(x.shape[1:3])

        stage_features = []
        for i, blk in enumerate(self.trunk.blocks):
            x = blk(x)
            if (i + 1) in self.stage_ends:
                # 转回 [B, C, H, W]
                stage_features.append(x.permute(0, 3, 1, 2))

        if self.use_fpn:
            # 通过 Neck + FPN
            features, pos = self.neck(stage_features)
            features = features[:4]
            if hasattr(self.neck, 'conv_s0'):
                features[0] = self.neck.conv_s0(features[0])
                features[1] = self.neck.conv_s1(features[1])
            return features
        else:
            return stage_features

    def get_output_channels(self):
        """返回每级特征的通道数，用于构建 fusion 模型"""
        return self._output_channels


def encode_pair(encoder, vi, ir):
    """可见光与红外沿 batch 维拼成一次前向，kernel 启动次数减半。

    Hiera 内部用 LayerNorm、无 BatchNorm，各样本独立，拼接不改变数值结果。
    """
    ir3 = ir.repeat(1, 3, 1, 1) if ir.shape[1] == 1 else ir
    feats = encoder(torch.cat([vi, ir3], dim=0))
    sam_vi, sam_ir = [], []
    for f in feats:
        a, b = f.chunk(2, dim=0)
        sam_vi.append(a)
        sam_ir.append(b)
    return sam_vi, sam_ir


if __name__ == "__main__":
    device = "cuda"

    # 1. 实例化编码器 (假设权重在 checkpoints/ 目录下)
    ckpt_path = "../pretrained_weights/sam2.1_hiera_base_plus.pt"
    encoder = SAM2HieraEncoder(
        ckpt_path=ckpt_path,
        freeze=True,  # 冻结主干，仅训练 Adapter
        device=device
    ).to(device)

    # 2. 模拟输入 (Batch_size=2, 单通道, 256x256)
    ir_input = torch.randn(2, 1, 256, 256).to(device)

    # 3. 提取特征
    features = encoder(ir_input)

    # 4. 验证输出形状
    print(f"每层通道数：{encoder.get_output_channels()}")
    print(f"第1层 (跳跃连接1): {features[0].shape}")  # 期望: [2, 64, 64, 64]
    print(f"第2层 (跳跃连接2): {features[1].shape}")  # 期望: [2, 128, 32, 32]
    print(f"第3层 (跳跃连接3): {features[2].shape}")  # 期望: [2, 320, 16, 16]
    print(f"第4层 (送瓶颈层): {features[3].shape}")   # 期望: [2, 448, 8, 8]
