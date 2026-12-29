"""SCAFusion 训练脚本：冻结 SAM2 主干与 CLIP，仅训练融合网络 SCAFusion。"""

import argparse
import logging
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.clip_ext import ClipExtractor
from model.fusion import SCAFusion
from model.loss import FusionLoss
from model.sam_ext import SAM2HieraEncoder, encode_pair
from utils.dataset import (
    Compose,
    ImagePairFeatureDataset,
    RandomCropPair,
    RandomFlipPair,
    Resize_32,
    ToTensor,
)

LOSS_KEYS = ("intensity", "ssim", "color",
             "gradient", "contrast", "consistency")
LOSS_ABBR = {"intensity": "inten", "ssim": "ssim", "color": "color",
             "gradient": "grad", "contrast": "contrast", "consistency": "consist"}


# --------------------------------------------------------------- 1. 参数
def parse_args():
    p = argparse.ArgumentParser(description="SCAFusion training")
    # 数据与路径
    p.add_argument("--dataroot", type=str, default="./dataset")
    p.add_argument("--dataname", type=str, default="MSRS")
    p.add_argument("--save-dir", type=str, default="./checkpoints")
    p.add_argument("--sam-dir", type=str,
                   default="./pretrained_weights/sam2.1_hiera_base_plus.pt")
    p.add_argument("--clip-name", type=str, default="ViT-B/16")
    p.add_argument("--clip-pretrained", type=str,
                   default="./pretrained_weights/open_clip_vit_b_pytorch_model.bin")
    # 训练超参
    p.add_argument("--epoch", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup-epochs", type=int, default=5,
                   help="线性 warmup 轮数")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=40,
                   help="每隔多少轮保存一次检查点，<=0 关闭")
    p.add_argument("--resume", type=str, default=None,
                   help="从检查点恢复训练，传入 .pth 路径")
    # 运行环境
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true",
                   help="启用混合精度（更快、显存更省，仅 CUDA 生效）")
    p.add_argument("--deterministic", action="store_true",
                   help="强制 cudnn 确定性算法，结果可完全复现但更慢")
    return p.parse_args()


# -------------------------------------------------------- 2. 运行环境
def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def build_logger(save_dir: str) -> logging.Logger:
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(
        save_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = logging.getLogger("fusion")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    logger.propagate = False
    return logger


def resolve_device(name: str) -> torch.device:
    return torch.device(name if torch.cuda.is_available() else "cpu")


def build_grad_scaler(device: torch.device, enabled: bool):
    """AMP 关闭时返回空 scaler，调用方无需分支。"""
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def format_losses(losses: dict) -> str:
    return " ".join(f"{LOSS_ABBR[k]}={losses[k]:.4f}" for k in LOSS_KEYS)


# -------------------------------------------------------- 3. 学习率调度
def build_scheduler(optimizer, args):
    """warmup 轮线性升温，其后余弦衰减到 lr * 1e-2。"""
    warmup, total, min_ratio = args.warmup_epochs, args.epoch, 0.01

    def lr_lambda(epoch):
        if epoch < warmup:
            return max(min_ratio, (epoch + 1) / warmup)
        progress = (epoch - warmup) / max(total - warmup, 1)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ------------------------------------------------------------ 4. 训练器
class Trainer:
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.device = resolve_device(args.device)
        self.use_amp = bool(args.amp and self.device.type == "cuda")
        self.scaler = build_grad_scaler(self.device, self.use_amp)

        self.net = SCAFusion().to(self.device)
        self.encoder = SAM2HieraEncoder(
            ckpt_path=args.sam_dir, freeze=True,
            device=self.device, image_size=256,
        ).to(self.device)
        self.clip_ext = ClipExtractor(
            args.clip_name, args.clip_pretrained).to(self.device)
        self.criterion = FusionLoss().to(self.device)
        # 训练时关掉输出标定：损失必须监督未标定的强度场，理由见 OutputCalibrator
        self.net.use_calibrator = False

        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=args.lr,
            weight_decay=1e-4, betas=(0.9, 0.999),
        )
        self.scheduler = build_scheduler(self.optimizer, args)
        self.train_loader, self.val_loader = self._build_loaders()

        self.start_epoch = 1
        self.best_val_loss = float("inf")
        if args.resume:
            self._resume(args.resume)

    # ---- 数据 ----
    def _build_loaders(self):
        args = self.args
        pin = self.device.type == "cuda"
        train_transform = Compose([
            RandomCropPair(256),
            RandomFlipPair(horizontal_prob=0.5, vertical_prob=0.3),
            ToTensor(),
        ])
        val_transform = Compose([Resize_32(), ToTensor()])

        train_set = ImagePairFeatureDataset(
            args.dataroot, args.dataname, phase="train", transform=train_transform)
        val_set = ImagePairFeatureDataset(
            args.dataroot, args.dataname, phase="test", transform=val_transform)

        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=pin, drop_last=True,
            persistent_workers=args.num_workers > 0,
            prefetch_factor=4 if args.num_workers > 0 else None,
        )
        val_workers = min(args.num_workers, 2)
        val_loader = DataLoader(
            val_set, batch_size=1, shuffle=False,
            num_workers=val_workers, pin_memory=pin,
            persistent_workers=val_workers > 0,
        )
        return train_loader, val_loader

    # ---- 断点 ----
    def _resume(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        self.start_epoch = ckpt["epoch"] + 1
        self.logger.info(f"Resumed from {path} (epoch {ckpt['epoch']})")

    def _save(self, path, epoch):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "args": vars(self.args),
        }, path)

    # ---- 单轮 ----
    def run_epoch(self, loader, train: bool):
        self.net.train(train)
        self.encoder.eval()
        self.clip_ext.eval()

        n_batches = len(loader)
        logger = self.logger
        total, sub_total = 0.0, dict.fromkeys(LOSS_KEYS, 0.0)
        t0 = time.time()
        log_every = max(n_batches // 2, 1)

        for i, (vi, ir, _) in enumerate(loader):
            vi = vi.to(self.device, non_blocking=True)   # (B,3,H,W)
            ir = ir.to(self.device, non_blocking=True)   # (B,1,H,W)

            with torch.set_grad_enabled(train):
                # 冻结编码器始终跑 fp32：SAM2/CLIP 在 fp16 下易出 NaN
                with torch.no_grad():
                    sam_vi, sam_ir = encode_pair(self.encoder, vi, ir)
                    clip_feats = self.clip_ext(vi)

                with torch.autocast(self.device.type, enabled=self.use_amp):
                    fused_rgb = self.net(vi, ir, sam_vi, sam_ir, clip_feats)

                # 损失同样回到 fp32：SSIM 与局部方差对精度敏感
                with torch.autocast(self.device.type, enabled=False):
                    loss, losses = self.criterion(fused_rgb.float(), vi, ir)

                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.net.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            total += loss.item()
            for k in LOSS_KEYS:
                sub_total[k] += losses[k].item()

            if train and ((i + 1) % log_every == 0 or (i + 1) == n_batches):
                logger.info(f"Epoch [{i + 1:04d}/{n_batches}] "
                            f"loss={loss.item():.4f} "
                            f"elapsed={time.time() - t0:.1f}s")

        avg = total / max(n_batches, 1)
        avg_sub = {k: v / max(n_batches, 1) for k, v in sub_total.items()}
        return avg, avg_sub

    # ---- 主循环 ----
    def fit(self):
        args = self.args
        for epoch in range(self.start_epoch, args.epoch + 1):
            lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(
                f"== Epoch {epoch:03d}/{args.epoch}  lr={lr:.2e} ==")

            train_loss, train_sub = self.run_epoch(
                self.train_loader, train=True)
            val_loss, val_sub = self.run_epoch(self.val_loader, train=False)
            self.scheduler.step()

            self.logger.info(
                f"Train: {train_loss:.4f}  ({format_losses(train_sub)})")
            self.logger.info(
                f"Val  : {val_loss:.4f}  ({format_losses(val_sub)})")

            # 融合任务无真值，这里的 best 只是训练损失最小，不能代表指标最优
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_path = os.path.join(args.save_dir, "best.pth")
                self._save(best_path, epoch)
                self.logger.info(
                    f"  ★ Best model saved → {best_path} (val={val_loss:.4f})")

            if args.save_every > 0 and epoch % args.save_every == 0:
                ckpt_path = os.path.join(
                    args.save_dir, f"epoch_{epoch:03d}.pth")
                self._save(ckpt_path, epoch)
                self.logger.info(f"  Checkpoint saved → {ckpt_path}")

        self.logger.info(
            f"\nTraining finished. Best val loss = {self.best_val_loss:.4f}")
        return self.best_val_loss


# -------------------------------------------------------------- 5. 入口
def main():
    args = parse_args()
    set_seed(args.seed, deterministic=args.deterministic)
    logger = build_logger(args.save_dir)
    device = resolve_device(args.device)

    logger.info("=" * 56)
    logger.info("SCAFusion training")
    logger.info(f"  device        : {device}")
    logger.info(f"  dataname      : {args.dataname}")
    logger.info(f"  epochs        : {args.epoch}")
    logger.info(f"  batch size    : {args.batch_size}")
    logger.info(f"  lr            : {args.lr}  (warmup {args.warmup_epochs})")
    logger.info(f"  amp           : {args.amp and device.type == 'cuda'}")
    logger.info(f"  deterministic : {args.deterministic}")
    logger.info(f"  save dir      : {args.save_dir}")
    logger.info("=" * 56)

    trainer = Trainer(args, logger)
    logger.info(f"  train batches : {len(trainer.train_loader)}  "
                f"val batches : {len(trainer.val_loader)}")
    trainer.fit()


if __name__ == "__main__":
    main()
