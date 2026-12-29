### 基于 clip 与 sam 的图像融合

#### 训练 & 测试

```bash
conda deactivate
conda activate myfuse
nohup python train.py > out.log 2>&1 &

```bash
./test.sh