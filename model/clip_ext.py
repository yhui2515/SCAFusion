import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

# 假设 create_model_from_pretrained 已定义
from open_clip import create_model_from_pretrained


class ClipExtractor(nn.Module):
    """
    CLIP 特征提取器
    从 ViT 中提取空间特征图，支持任意输入尺寸（需为 patch_size 的整数倍）
    """

    def __init__(self, clip_name: str, pretrained: str):
        super().__init__()
        model, _ = create_model_from_pretrained(
            clip_name, pretrained)
        self.model = model.eval()

        # 预训练图像尺寸（通常为 224）
        img_size = self.model.visual.image_size
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        self.pretrain_img_size = img_size

        # patch 大小（如 16）
        patch_size = self.model.visual.patch_size
        # 统一为整数（正方形）
        if isinstance(patch_size, (tuple, list)):
            assert patch_size[0] == patch_size[1], "非正方形 patch 暂不支持"
            self.patch_size = patch_size[0]
        else:
            self.patch_size = patch_size

        # 保存原始位置编码（用于恢复）
        self._positional_embd = nn.Parameter(
            self.model.visual.positional_embedding.data.clone()
        )

        self._patch_cache: Optional[torch.Tensor] = None
        # 位置编码按输入尺寸插值的结果缓存：同一数据集内尺寸固定，避免每张图重算
        self._pos_embed_cache = {}

        # 只注册一次 hook，常驻捕获最后一层输出
        self.model.visual.transformer.resblocks[-1].register_forward_hook(
            lambda module, inp, out: setattr(self, "_patch_cache", out))

    @staticmethod
    def resize_pos_embed(
        pos_embed: torch.Tensor,
        input_shape: Tuple[int, int],
        pos_shape: Tuple[int, int],
        mode: str = "bicubic"
    ) -> torch.Tensor:
        """
        对 ViT 的位置编码进行空间插值，以适应新的 patch 网格尺寸。
        Args:
            pos_embed: [B, L, C] 原始位置编码
            input_shape: (H_new, W_new) 目标 patch 网格大小
            pos_shape: (H_old, W_old) 原始 patch 网格大小
            mode: 插值方式 ('bilinear', 'bicubic')
        Returns:
            [B, 1+H_new*W_new, C] 调整后的位置编码
        """
        assert pos_embed.ndim == 3, "pos_embed must be [B, L, C]"
        pos_h, pos_w = pos_shape
        cls_token = pos_embed[:, 0:1, :]                     # [B, 1, C]
        spatial_tokens = pos_embed[:, -pos_h *
                                   pos_w:, :]   # [B, pos_h*pos_w, C]

        B, _, C = spatial_tokens.shape
        spatial_tokens = spatial_tokens.reshape(B, pos_h, pos_w, C)
        spatial_tokens = spatial_tokens.permute(
            0, 3, 1, 2)  # [B, C, pos_h, pos_w]

        # 插值到目标尺寸
        spatial_tokens = F.interpolate(
            spatial_tokens,
            size=input_shape,
            mode=mode,
            align_corners=False,
        )  # [B, C, H_new, W_new]

        spatial_tokens = torch.flatten(
            spatial_tokens, 2)    # [B, C, H_new*W_new]
        spatial_tokens = spatial_tokens.transpose(
            1, 2)      # [B, H_new*W_new, C]

        new_pos_embed = torch.cat([cls_token, spatial_tokens], dim=1)
        return new_pos_embed

    @torch.no_grad()
    def extract_feat(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        从图像中提取空间特征图。
        Args:
            inputs: [B, C, H, W] 已归一化的图像张量
        Returns:
            [B, D, H_feat, W_feat] 空间特征图，其中 H_feat = H // patch_size
        """
        B, C, H, W = inputs.shape
        hw_shape = (H // self.patch_size, W // self.patch_size)
        x_len = hw_shape[0] * hw_shape[1]
        pos_len = self.model.visual.positional_embedding.shape[0]

        # 如果输入尺寸与预训练尺寸不一致，调整位置编码（同尺寸只插值一次）
        if x_len != pos_len:
            pretrain_h = self.pretrain_img_size[0] // self.patch_size
            pretrain_w = self.pretrain_img_size[1] // self.patch_size
            expected_len = pretrain_h * pretrain_w + 1
            if pos_len != expected_len:
                raise ValueError(
                    f"Unexpected pos_len: {pos_len}, expected {expected_len}"
                )

            cached = self._pos_embed_cache.get(hw_shape)
            if cached is None:
                cached = self.resize_pos_embed(
                    self._positional_embd[None],
                    hw_shape,
                    (pretrain_h, pretrain_w),
                    "bicubic"
                )[0]
                self._pos_embed_cache[hw_shape] = cached
            self.model.visual.positional_embedding.data = cached

        self._patch_cache = None
        try:
            _ = self.model(inputs)
            v = self._patch_cache  # [seq_len, B, C]
        finally:
            # 恢复原始位置编码（非常重要）
            self.model.visual.positional_embedding.data = self._positional_embd

        # 后处理：LayerNorm → 去掉 [CLS] → 重排为空间特征图
        v = self.model.visual.ln_post(v)
        n_tokens = hw_shape[0] * hw_shape[1] + 1
        if v.shape[0] == n_tokens:
            v = v.transpose(0, 1)                  # [L, B, C] -> [B, L, C]
        # 去掉 [CLS] -> [B, patches, D]
        v = v[:, 1:, :]
        v = v.reshape(B, hw_shape[0], hw_shape[1], -1)
        v = v.permute(0, 3, 1, 2).contiguous()    # [B, C_feat, H_feat, W_feat]
        return v

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """前向入口，直接返回特征图（假设输入已经过标准化等预处理）"""
        if next(self.model.parameters()).device != inputs.device:
            self.model.to(inputs.device)
        return self.extract_feat(inputs)


def main():
    from PIL import Image
    from torchvision.transforms import functional as F
    import numpy as np
    import cv2

    device = "cuda" if torch.cuda.is_available() else "cpu"

    image_path = "../dataset/test/RoadScene/ir/FLIR_00006.jpg"
    image = Image.open(image_path).convert("RGB")
    image = F.to_tensor(image).to(device)
    image = image.unsqueeze(0)  # [B, C, H, W]

    ext_net = ClipExtractor(
        "ViT-B-16", "../pretrained_weights/open_clip_vit_b_pytorch_model.bin").to(device)
    feat = ext_net(image)
    feat = nn.functional.interpolate(
        feat, image.shape[-2:], mode="bilinear", align_corners=False)
    feat = feat.mean(dim=1, keepdim=True)
    feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
    feat = feat.squeeze(0).squeeze(0)
    feat_img = feat.detach().cpu().numpy()
    feat_img = (feat_img * 255).astype(np.uint8)
    cv2.imwrite("clip_show.png", feat_img)


if __name__ == "__main__":
    main()
