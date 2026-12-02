# CMDiff: Clip-guided Multi-dimension Mamba Diffusion Model for Low-Light Image Enhancement

This repository is the official implementation of **CMDiff**, a diffusion-based framework for
low-light image enhancement.

> **CMDiff: Clip-guided multi-dimension mamba diffusion model for low light image enhancement**
> Chengbo Yu, Dengshi Li, Jia Wei, Yulin Wu, Aolei Chen.
> *Image and Vision Computing*, 2025. DOI: [10.1016/j.imavis.2025.105787](https://doi.org/10.1016/j.imavis.2025.105787)

## Overview

CMDiff combines a **denoising diffusion probabilistic model (DDPM)** with a **multi-dimension
Mamba** noise predictor and **CLIP** feature guidance. The complementary noisy input is used
as a conditional diffusion prior, and CLIP is adopted both for feature fusion and as an
auxiliary supervision source.

## Results

CMDiff achieves state-of-the-art performance on three public low-light benchmarks
(see [docs/RESULTS.md](docs/RESULTS.md) for full tables):

| Dataset         | PSNR ↑  | SSIM ↑  | LPIPS ↓ |
|-----------------|---------|---------|---------|
| LOL-v2 (Syn)    | 26.517  | 0.9344  | 0.0858  |
| LSRW (Huawei)   | 27.435  | 0.8885  | 0.3446  |
| LOL-v1          | 30.006  | 0.9251  | 0.1276  |

## Repository structure

```
CMDiff/
├── config.json                # baseline (UNet) configuration
├── config_clip.json           # CLIP-guided configuration
├── config_mamba.json          # Mamba configuration
├── config_mamba_clip.json     # Mamba + CLIP configuration
├── config_mamba_clip_LSRW.json# Mamba + CLIP (LSRW dataset) configuration
├── dataset.py                 # data loader (MFI_Dataset)
├── Diffusion.py               # Gaussian diffusion model
├── Diffusion_.py              # diffusion model (variant)
├── inference.py               # baseline inference
├── inference_clip.py          # CLIP-guided inference
├── inference_mamba.py         # Mamba inference
├── inference_mamba_clip.py    # Mamba + CLIP inference
├── train.py                   # baseline training
├── train_clip.py              # CLIP-guided training
├── train_mamba.py             # Mamba training
├── train_mamba_clip.py        # Mamba + CLIP training
├── utils.py                   # logging / tensorboard / checkpoint helpers
├── requirements.txt
├── LICENSE
├── .gitattributes
├── docs/
│   ├── RESULTS.md             # quantitative results (markdown tables)
│   └── CMDiff_metrics.xlsx    # raw metrics spreadsheet
├── evaluation/
│   └── evaluate_metrics.py    # PSNR / SSIM / LPIPS evaluator
└── Condition_Noise_Predictor/ # noise predictor (UNet + Mamba variants)
    ├── UNet.py
    ├── UNet_clip.py
    ├── UNet_mamba.py
    ├── UNet_ours.py
    ├── UNet_ours_wo_channel.py
    ├── UNet_ours_wo_mutil.py
    ├── mamba.py
    ├── mamba_wo_channel.py
    ├── mamba_wo_mutil.py
    ├── channel_attention.py
    └── mamba_base/            # Mamba / selective-scan kernels
        ├── mamba_simple.py
        └── selective_scan_interface.py
```

## Dependencies

The code was developed and tested with **Python 3.10 + PyTorch 2.x + CUDA**. Install the core
packages:

```bash
pip install torch torchvision numpy tqdm timm einops opencv-python pillow tensorboard scikit-image
```

CLIP (provides `import clip`):

```bash
pip install git+https://github.com/openai/CLIP.git
```

Mamba & selective-scan CUDA ops (GPU-only):

```bash
pip install mamba-ssm causal-conv1d
```

## Dataset

CMDiff expects each split to contain `Low/` and `Normal/` sub-directories (e.g. the
[LOL-v2](https://daooshee.github.io/BMVC2017/) dataset):

```
Dataset/
└── LOL-v2/
    └── Synthetic/
        ├── Train/
        │   ├── Low/
        │   └── Normal/
        └── Test/
            ├── Low/
            └── Normal/
```

Update the dataset paths in the model-specific `config*.json` files before training.

## Training

Train the full **Mamba + CLIP** model (the main CMDiff variant):

```bash
python train_mamba_clip.py
```

Other variants:

```bash
python train.py              # baseline UNet
python train_clip.py         # CLIP-guided
python train_mamba.py        # Mamba
```

Each training script reads its matching `config*.json` file (see the script header). Logs are
written to `logs/` and checkpoints to `weight/`.

## Inference

```bash
python inference_mamba_clip.py   # Mamba + CLIP
```

## Evaluation

Compute PSNR / SSIM / LPIPS on a restored-vs-ground-truth folder pair:

```bash
python evaluation/evaluate_metrics.py \
    --gt   ./Test/LOLv2/Norm \
    --pred ./Test/LOLv2/ours \
    --out  ./results_lolv2.txt
```

## Comparison with baselines

CMDiff is compared against state-of-the-art low-light enhancement methods, each run with its
official implementation under the same evaluation protocol (PSNR / SSIM / LPIPS):

| Method         | Reference                                   |
|----------------|---------------------------------------------|
| KinD           | Zhang et al., *Kindling the darkness*, BMVC 2019 |
| MIRNetv2       | Zamir et al., TPAMI 2021                    |
| RetinexNet     | Wei et al., BMVC 2018                       |
| SCI            | Ma et al., CVPR 2022                        |
| Zero-DCE       | Guo et al., CVPR 2020                       |
| RUAS           | Liu et al., CVPR 2021                       |
| URetinexNet    | Wu et al., CVPR 2022                        |
| PYDiff         | (diffusion-based, 2023)                     |
| LLFlow         | Wang et al., ECCV 2022                      |

See [docs/RESULTS.md](docs/RESULTS.md) for the full quantitative comparison.

## Citation

If you use this code, please cite:

```bibtex
@article{yu2025cmdiff,
  title   = {CMDiff: Clip-guided multi-dimension mamba diffusion model for low light image enhancement},
  author  = {Chengbo Yu and Dengshi Li and Jia Wei and Yulin Wu and Aolei Chen},
  journal = {Image and Vision Computing},
  volume  = {165},
  pages   = {105787},
  year    = {2025},
  doi     = {10.1016/j.imavis.2025.105787}
}
```

## License

This project is released under the [MIT License](LICENSE).
