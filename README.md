# SCAFusion: Structure-Context Adaptive Fusion for Infrared and Visible Images

## Environment and Dependencies

- **Python**: 3.10
- **Main dependencies**: PyTorch (≥2.5.1), torchvision (≥0.20.1), NumPy, Pillow, tqdm, `open_clip_torch`, and SAM 2 (`sam2`).
- Runs on GPU by default; use `--device` to select a device.

### Installing SAM 2

Install SAM 2 from source (see the official [SAM 2 README](https://github.com/facebookresearch/sam2#installation)):

```bash
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .
```

Before installing, make sure the environment has `torch>=2.5.1` and `torchvision>=0.20.1`, and that the CUDA Toolkit matches the installed PyTorch. If `nvcc` is unavailable, install a matching CUDA Toolkit first. On Windows, the official README recommends WSL (Ubuntu). If installation reports `Failed to build the SAM 2 CUDA extension`, you can generally ignore it, as the official README notes that only some post-processing functionality may be affected.

After installation, verify from any directory:

```bash
python -c "import sam2; print(sam2.__file__)"
```

This project uses the SAM 2.1 configuration `configs/sam2.1/sam2.1_hiera_b+.yaml` and loads the model through `sam2.build_sam.build_sam2`. Only the `trunk` and `neck` of its `image_encoder` are used, and both are frozen.

Install the remaining dependencies:

```bash
pip install numpy pillow tqdm open_clip_torch
```

## Weights

Download all three weights from the [SCAFusion Weight Google Drive folder](https://drive.google.com/drive/folders/1TIqcjFoXXRBsJJQNau1EEz8VyztL5-ae?usp=sharing) and place them in the project's `pretrained_weights/` directory.

`best.pth` is the trained SCAFusion fusion-network checkpoint. Pass it to `--checkpoint` for testing (the default location is `checkpoints/best.pth`), or resume training with `--resume`. The other two are pretrained backbone weights: SAM 2.1 Hiera-B+ is passed to `--sam-dir` (default `pretrained_weights/sam2.1_hiera_base_plus.pt`), and OpenCLIP ViT-B/16 to `--clip-pretrained` (default `pretrained_weights/open_clip_vit_b_pytorch_model.bin`, which corresponds to the downloaded file `open_clip_vitb16_pytorch_model.bin`).

## Training

Basic command:

```bash
python train.py
```

By default it trains on the `MSRS` dataset for 100 epochs and saves checkpoints and logs to `checkpoints/`. Example with explicit weights and training parameters:

```bash
python train.py \
  --dataname MSRS \
  --batch-size 12 --lr 4e-4 --epoch 100 --device cuda \
  --sam-dir ./pretrained_weights/sam2.1_hiera_base_plus.pt \
  --clip-name "ViT-B/16" \
  --clip-pretrained ./pretrained_weights/open_clip_vit_b_pytorch_model.bin \
  --save-dir ./checkpoints
```

Training loads the frozen SAM 2.1 and CLIP weights and optimizes only the SCAFusion adapters, fusion layers, router, and decoder. Resume from a checkpoint with `--resume ./checkpoints/best.pth`. The dataset layout is `dataset/{train,test}/<dataname>/{vi,ir}`; paired visible and infrared images must share the same filename (extensions may differ).

## Testing

With a trained `best.pth`:

```bash
python test.py \
  --dataname RoadScene \
  --checkpoint ./checkpoints/best.pth \
  --sam-dir ./pretrained_weights/sam2.1_hiera_base_plus.pt \
  --clip-pretrained ./pretrained_weights/open_clip_vit_b_pytorch_model.bin \
  --output-dir ./results_seed42
```

Fused images are saved to `results_seed42/RoadScene/`. Testing requires all three weights: SAM 2.1, CLIP, and the SCAFusion checkpoint. `best.pth` is not needed to start `python train.py`.

