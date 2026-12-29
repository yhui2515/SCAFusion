# SCAFusion: Structure-Context Adaptive Fusion for Infrared and Visible Images

## 环境

- **Python**: 3.10
- **主要依赖**: PyTorch、torchvision、NumPy、Pillow、tqdm、`open_clip_torch`；SAM 2（`sam2` 包，含 Hydra、OmegaConf、iopath）。
- **预训练权重**: 默认从 `pretrained_weights/` 读取 `sam2.1_hiera_base_plus.pt` 和 `open_clip_vit_b_pytorch_model.bin`；也可通过命令行参数指定其他路径。

## 训练

```bash
python train.py
```

默认使用 `MSRS` 数据、训练 100 个 epoch，检查点和日志保存到 `checkpoints/`。常用参数示例：

```bash
python train.py --dataname MSRS --batch-size 12 --lr 4e-4 --epoch 100 --device cuda
```

## 测试

```bash
python test.py --checkpoint checkpoints/best.pth --dataname RoadScene --output-dir results_seed42
```

融合结果保存到 `results_seed42/RoadScene/`。默认数据根目录为 `./dataset`，图像放在 `dataset/{train,test}/<dataname>/{vi,ir}`，成对的可见光与红外图像需文件名一致。

