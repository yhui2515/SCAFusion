"""SCAFusion 测试脚本：用训练好的权重为每个数据集生成融合结果。"""

import os
import argparse

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm


# 1. 参数


def parse_test_args():
    parser = argparse.ArgumentParser(description="model testing ")
    parser.add_argument("--dataroot", type=str, default="./dataset")
    parser.add_argument("--dataname", type=str, default="RoadScene")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/best.pth", help="模型检查点路径")
    parser.add_argument("--sam-dir", type=str,
                        default="./pretrained_weights/sam2.1_hiera_base_plus.pt")
    parser.add_argument("--clip-name", type=str, default="ViT-B/16")
    parser.add_argument("--clip-pretrained", type=str,
                        default="./pretrained_weights/open_clip_vit_b_pytorch_model.bin")
    parser.add_argument("--output-dir", type=str,
                        default="./results_seed42", help="测试结果保存目录")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader 工作进程数，0 表示主进程加载")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="每批图像对数；数据集内图像尺寸一致时可调大提速")
    parser.add_argument("--amp", action="store_true",
                        help="融合网络用 fp16 推理（SAM2/CLIP 仍为 fp32）")
    parser.add_argument("--tf32", action="store_true",
                        help="启用 TF32 矩阵乘，更快但数值有 1e-3 级差异")
    parser.add_argument("--clip-size", type=int, default=0,
                        help=">0 时先把输入缩到该边长再送 CLIP（默认 0 = 全分辨率，结果与训练口径一致）")
    return parser.parse_args()


def setup_backend(args, device):
    if device.type != "cuda":
        return False
    torch.backends.cudnn.benchmark = True
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return args.amp


# 2. 结果保存


def save_batch_rgb(fused_rgb: torch.Tensor, names, out_dir: str, dataname: str) -> None:
    """保存网络融合结果，扩展名沿用源图格式。

    动态范围对齐已在网络内完成（model/fusion.py 的 OutputCalibrator），
    这里只做 8bit 量化，不再有任何后处理，保证指标度量的就是网络输出。
    """
    out_subdir = os.path.join(out_dir, dataname)
    os.makedirs(out_subdir, exist_ok=True)

    for i, name in enumerate(names):
        img = fused_rgb[i].clamp(0.0, 1.0).detach().cpu()

        # save_image 的 kwargs 会转给 make_grid，不认 quality/subsampling，JPEG 必须走 PIL
        arr = (img.permute(1, 2, 0).contiguous().numpy()
               * 255.0).round().astype("uint8")
        path = os.path.join(out_subdir, name)
        if os.path.splitext(name)[1].lower() in (".jpg", ".jpeg"):
            # 质量 95 对齐 cv2.imwrite 默认值；关闭色度下采样以免削弱色彩
            Image.fromarray(arr).save(path, quality=95, subsampling=0)
        else:
            Image.fromarray(arr).save(path)


# 3. 数据


def build_test_dataloader(args):
    from utils.dataset import ImagePairFeatureDataset, Compose, Resize_32, ToTensor
    test_transform = Compose([Resize_32(), ToTensor()])
    test_set = ImagePairFeatureDataset(
        args.dataroot, args.dataname, phase="test", transform=test_transform
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )
    return test_loader


# 4. 主流程


@torch.no_grad()
def test():
    args = parse_test_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_amp = setup_backend(args, device)

    from model.fusion import SCAFusion
    from model.sam_ext import SAM2HieraEncoder, encode_pair
    from model.clip_ext import ClipExtractor

    net = SCAFusion().to(device)
    encoder = SAM2HieraEncoder(
        ckpt_path=args.sam_dir, freeze=True, device=device).to(device)
    clip_ext = ClipExtractor(args.clip_name, args.clip_pretrained).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model"])
    del ckpt

    net.eval()
    encoder.eval()
    clip_ext.eval()
    for module in (net, encoder, clip_ext):
        for p in module.parameters():
            p.requires_grad_(False)

    test_loader = build_test_dataloader(args)
    os.makedirs(args.output_dir, exist_ok=True)

    pbar = tqdm(test_loader, total=len(test_loader), desc="Testing", ncols=100)
    for vi, ir, names in pbar:
        vi = vi.to(device, non_blocking=True)
        ir = ir.to(device, non_blocking=True)

        sam_vi, sam_ir = encode_pair(encoder, vi, ir)

        # CLIP 在全分辨率下 token 数是 224x224 的数倍，注意力开销按平方增长
        if args.clip_size > 0:
            clip_in = F.interpolate(vi, size=(args.clip_size, args.clip_size),
                                    mode="bilinear", align_corners=False)
        else:
            clip_in = vi
        clip_feats = clip_ext(clip_in)

        # 只让融合网络进 fp16：SAM2/CLIP 在 fp16 下容易出现 NaN
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            fused_rgb = net(vi, ir, sam_vi, sam_ir, clip_feats)

        save_batch_rgb(fused_rgb.float(), names,
                       args.output_dir, args.dataname)
        pbar.set_postfix({"saved": names[-1]})

    print(f"\n✓ 测试完成，结果保存至: {args.output_dir}/{args.dataname}")


if __name__ == "__main__":
    test()
