<div align="center">

# BiSem: Efficient Edge Video Semantic Communication via Binary-Weight Transformers and Data–Model–System Co-Design

Huihong Liang, Luping Xiang, Xuanyu Chen, Yubo Peng, and Kun Yang

*Manuscript submitted to IEEE TMC.*

[Model checkpoints](https://huggingface.co/Ronnie-lhh/BiSem) · [Installation](#installation) · [Quick start](#quick-start) · [CUDA evaluation](#cuda-evaluation) · [Training](#training) · [Video demo](#video-demo)

</div>

BiSem is a data–model–system co-designed framework for resource-constrained edge video transmission. At the data level, a temporal-change-aware selector transmits keyframes from each clip, while a parameter-efficient interpolator reconstructs the omitted frames. At the model level, the major linear projections of the Vision Transformer codec use 1-bit or 1.58-bit weights with INT8 activations. At the system level, packed-weight CUDA kernels, operator fusion, backend dispatch, and graph replay convert low-bit complexity reductions into measured GPU acceleration.

## Overview

![BiSem framework](assets/BiSem_framework.png)

- **Data-level compression:** reduces transmitted video data through learned keyframe selection.
- **Model-level compression:** reduces semantic encoder and decoder complexity through binary-weight quantization.
- **System-level acceleration:** speeds up end-to-end processing with custom CUDA kernels and runtime optimizations.

## Installation

```bash
git clone https://github.com/Ronnie-lhh/BiSem.git
cd BiSem

conda create -n bisem python=3.10 -y
conda activate bisem

pip install -r requirements.txt
```

FVD evaluation additionally requires `tensorflow`, `tensorflow-gan`, `tensorflow-hub`, and `six`.

## Checkpoints

Download all released checkpoints and cached evaluation weights from [Hugging Face](https://huggingface.co/Ronnie-lhh/BiSem):

```bash
hf download Ronnie-lhh/BiSem --include "checkpoints/**" --local-dir .
```

The download preserves the paths expected by the code:

```text
checkpoints/
├── bisem/          # Complete BiSem checkpoints for inference
├── pretrained/     # Encoder and decoder initialization for training
├── tfhub/          # I3D weights for FVD
└── torch/          # Cached LPIPS and FID backbone weights
```

### Model zoo

All released models process 16-frame clips at `224 × 224` with a 64-dimensional semantic channel.

| Checkpoint | Transmission | Weights | Activations | Configuration |
|---|---:|---:|---:|---|
| [Full FP32](https://huggingface.co/Ronnie-lhh/BiSem/blob/main/checkpoints/bisem/bisem_full_fp32.pth) | 16 / 16 frames | FP32 | FP32 | [`virat_fp32_clen16_cdim64.yml`](configs/virat_fp32_clen16_cdim64.yml) |
| [Full 1-bit](https://huggingface.co/Ronnie-lhh/BiSem/blob/main/checkpoints/bisem/bisem_full_1b.pth) | 16 / 16 frames | 1-bit | INT8 | [`virat_quant_w1_a8_clen16_cdim64.yml`](configs/virat_quant_w1_a8_clen16_cdim64.yml) |
| [Full 1.58-bit](https://huggingface.co/Ronnie-lhh/BiSem/blob/main/checkpoints/bisem/bisem_full_1.58b.pth) | 16 / 16 frames | 1.58-bit | INT8 | [`virat_quant_w1.58_a8_clen16_cdim64.yml`](configs/virat_quant_w1.58_a8_clen16_cdim64.yml) |
| [KF2 FP32](https://huggingface.co/Ronnie-lhh/BiSem/blob/main/checkpoints/bisem/bisem_kf2_fp32.pth) | 2 / 16 frames | FP32 | FP32 | [`virat_fp32_clen16_k2_cdim64.yml`](configs/virat_fp32_clen16_k2_cdim64.yml) |
| [KF4 FP32](https://huggingface.co/Ronnie-lhh/BiSem/blob/main/checkpoints/bisem/bisem_kf4_fp32.pth) | 4 / 16 frames | FP32 | FP32 | [`virat_fp32_clen16_k4_cdim64.yml`](configs/virat_fp32_clen16_k4_cdim64.yml) |
| [KF4 1-bit](https://huggingface.co/Ronnie-lhh/BiSem/blob/main/checkpoints/bisem/bisem_kf4_1b.pth) | 4 / 16 frames | 1-bit | INT8 | [`virat_quant_w1_a8_clen16_k4_cdim64.yml`](configs/virat_quant_w1_a8_clen16_k4_cdim64.yml) |
| [KF4 1.58-bit](https://huggingface.co/Ronnie-lhh/BiSem/blob/main/checkpoints/bisem/bisem_kf4_1.58b.pth) | 4 / 16 frames | 1.58-bit | INT8 | [`virat_quant_w1.58_a8_clen16_k4_cdim64.yml`](configs/virat_quant_w1.58_a8_clen16_k4_cdim64.yml) |
| [KF8 FP32](https://huggingface.co/Ronnie-lhh/BiSem/blob/main/checkpoints/bisem/bisem_kf8_fp32.pth) | 8 / 16 frames | FP32 | FP32 | [`virat_fp32_clen16_k8_cdim64.yml`](configs/virat_fp32_clen16_k8_cdim64.yml) |

## Data preparation

BiSem currently supports [VIRAT](https://data.kitware.com/#collection/56f56db28d777f753209ba9f/folder/56f57e748d777f753209bed7). You can also extend the code to support other video datasets. Extract each video into ordered JPEG frames using the following layout:

```text
data/
└── virat/
    ├── train/<scene>/<video>/*.jpg
    ├── val/<scene>/<video>/*.jpg
    └── eval/<scene>/<video>/*.jpg
```

For VIRAT-style source videos, the preprocessing script creates the train/val split and extracts frames:

```bash
python -m scripts.video_process --source-root /path/to/videos --output-root data/virat
```

The eval split is constructed separately. For each scene, randomly select one video and sample one 10-second clip from it, then extract the sampled clip into `data/virat/eval/<scene>/<video>/*.jpg`.

## Quick start

Evaluate the released 1.58-bit KF4 model on the VIRAT evaluation split:

```bash
python -m scripts.eval_performance \
    --ckpt checkpoints/bisem/bisem_kf4_1.58b.pth \
    --exp-dir outputs/<exp_dir> \
    --data eval \
    --clip-len 16 \
    --use-keyframes \
    --num-keyframes 4 \
    --use-quant \
    --w-mode b1.58 \
    --a-mode int8 \
    --channel awgn \
    --channel-dim 64 \
    --batch-size 16
```

Results are written to `outputs/<exp_dir>/`. The evaluation requires a CUDA-capable device.

`--channel-dim` sets the number of transmitted features per semantic token. It is part of the model architecture and must match the checkpoint; all released checkpoints use `64`.

For other checkpoints, keep the architecture flags consistent with the [model zoo](#model-zoo): omit `--use-keyframes` for full-frame models, omit `--use-quant` for FP32 models, and use `--w-mode b1` for 1-bit models.

## CUDA evaluation

Build the `bisem_cuda_kernels` extension from the repository root.

```bash
# RTX 5090
TORCH_CUDA_ARCH_LIST=12.0 python -m pip install --no-build-isolation ./kernels

# Jetson Orin NX
TORCH_CUDA_ARCH_LIST=8.7 python -m pip install --no-build-isolation ./kernels
```

Benchmark Key-1B on one 16-frame clip at 10 dB AWGN:

```bash
python -m scripts.eval_cuda_perf \
    --device rtx5090 \
    --ckpt checkpoints/bisem/bisem_kf4_1b_cuda.pth \
    --exp-dir outputs/<exp_dir> \
    --use-keyframes --use-quant --w-mode b1 --use-cuda-kernel
```

Use `--device jetson-orin-nx` for Jetson. The benchmark reports power and energy by default. Install `nvidia-ml-py` on RTX or make sure `tegrastats` is available on Jetson.

The four `*_cuda.pth` files on [Hugging Face](https://huggingface.co/Ronnie-lhh/BiSem#cuda-inference-checkpoints) store low-bit packed weights. To export a packed checkpoint from a quantized PyTorch checkpoint:

```bash
python -m kernels.convert_ckpt \
    --ckpt checkpoints/bisem/bisem_kf4_1b.pth \
    --out outputs/<exp_dir>/bisem_kf4_1b_cuda.pth \
    --use-keyframes --w-mode b1
```

## Training

The training entry point reads a YAML configuration and writes the results to `outputs/exp-*`:

```bash
# Full-frame FP32
python train.py --config configs/virat_fp32_clen16_cdim64.yml

# Four-keyframe, 1.58-bit weights and INT8 activations
python train.py --config configs/virat_quant_w1.58_a8_clen16_k4_cdim64.yml
```

Multi-GPU distributed training is available through `torchrun`. Set `--nproc-per-node` to the number of GPUs used on each node:

```bash
torchrun --standalone --nproc-per-node=2 train.py --config configs/virat_quant_w1.58_a8_clen16_k4_cdim64.yml --ddp-train
```

Evaluate the four-keyframe, 1.58-bit checkpoint produced by the training example above:

```bash
python infer.py \
    --exp-dir outputs/<exp_dir> \
    --dataset VIRAT \
    --batch-size 32 \
    --clip-len 16 \
    --use-keyframes \
    --num-keyframes 4 \
    --use-quant \
    --a-mode int8 \
    --w-mode b1.58 \
    --channel-dim 64 \
    --channel awgn
```

## Video demo

Use `video_demo.py` to reconstruct a complete video, enabling a visual evaluation of the model's performance. The example below uses the four-keyframe, 1.58-bit model:

```bash
python -m scripts.video_demo \
    --input-video outputs/<exp_dir>/video_demo/raw.mp4 \
    --output-dir outputs/<exp_dir>/video_demo \
    --exp-dir outputs/<exp_dir> \
    --snr 10 \
    --clip-len 16 \
    --batch-size 16 \
    --use-keyframes \
    --num-keyframes 4 \
    --use-quant \
    --a-mode int8 \
    --w-mode b1.58 \
    --channel-dim 64 \
    --channel awgn \
    --video-codec h264
```

`--exp-dir` must contain `checkpoints/sc_vit_quant_best.pth` for a quantized model or `checkpoints/sc_vit_best.pth` for an FP32 model. Add `--save-frames` to save individual reconstructed frames.

## Repository structure

```text
BiSem/
├── assets/              # Figures
├── checkpoints/         # Downloaded model and evaluation weights
├── configs/             # Experiment configurations
├── data/                # Dataset
├── kernels/             # CUDA extension
├── models/              # BiSem model
├── scripts/             # Preprocessing, evaluation, and profiling tools
├── utils/               # Reusable modules
├── train.py
├── infer.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Citation

If you find this project useful in your research, please consider cite:

```bibtex
@misc{liang_2026_bisem,
  title = {BiSem: Efficient Edge Video Semantic Communication via Binary-Weight Transformers and Data--Model--System Co-Design},
  author = {Huihong Liang and Luping Xiang and Xuanyu Chen and Yubo Peng and Kun Yang},
  year = {2026}
}
```

Citation metadata will be updated when a public paper becomes available.

## Acknowledgments

We thank the [BitNet](https://github.com/microsoft/BitNet) authors for their work on 1-bit LLMs, which inspired BiSem's weight quantization design.

## License

This project is released under the [Apache License 2.0](LICENSE).
