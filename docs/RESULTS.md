# Quantitative Results

Quantitative comparison of CMDiff against state-of-the-art low-light image
enhancement baselines on three public benchmark datasets. Higher **PSNR** and
**SSIM** are better; lower **LPIPS** is better.

The raw source of these tables is `docs/CMDiff_metrics.xlsx`.
The metrics can be recomputed with [`evaluation/evaluate_metrics.py`](../evaluation/evaluate_metrics.py).

## LOL-v2 (Synthetic)

| Method        | PSNR ↑  | SSIM ↑   | LPIPS ↓  |
|---------------|---------|----------|----------|
| KinD          | 9.580   | 0.3385   | 0.2399   |
| MIRNetv2      | 16.316  | 0.8271   | 0.2584   |
| RetinexNet    | 17.137  | 0.8070   | 0.2550   |
| SCI           | 8.045   | 0.2627   | 0.2421   |
| Zero-DCE      | 17.712  | 0.8405   | 0.1685   |
| RUAS          | 13.765  | 0.6775   | 0.3046   |
| URetinexNet   | 18.412  | 0.8621   | 0.1949   |
| PYDiff        | 20.702  | 0.8824   | 0.2296   |
| LLFlow        | 26.063  | 0.9595   | 0.0470   |
| **CMDiff (ours)** | **26.517** | **0.9344** | **0.0858** |

## LSRW (Huawei)

| Method        | PSNR ↑  | SSIM ↑   | LPIPS ↓  |
|---------------|---------|----------|----------|
| KinD          | 11.057  | 0.5361   | 0.3781   |
| MIRNetv2      | 10.176  | 0.5251   | 0.3657   |
| RetinexNet    | 17.618  | 0.6727   | 0.5095   |
| SCI           | 14.010  | 0.5986   | 0.4142   |
| Zero-DCE      | 15.341  | 0.6870   | 0.3770   |
| RUAS          | 11.383  | 0.4563   | 0.4726   |
| URetinexNet   | 20.219  | 0.7916   | 0.2841   |
| PYDiff        | 22.321  | 0.7094   | 0.3102   |
| LLFlow        | 20.950  | 0.6800   | 0.3200   |
| **CMDiff (ours)** | **27.435** | **0.8885** | **0.3446** |

## LOL-v1

| Method        | PSNR ↑  | SSIM ↑   | LPIPS ↓  |
|---------------|---------|----------|----------|
| KinD          | 18.764  | 0.8472   | 0.1829   |
| MIRNetv2      | 23.979  | 0.8911   | 0.1573   |
| RetinexNet    | 16.774  | 0.5847   | 0.4739   |
| SCI           | 13.806  | 0.6396   | 0.3584   |
| Zero-DCE      | 14.797  | 0.6846   | 0.3352   |
| RUAS          | 11.309  | 0.5112   | 0.3881   |
| URetinexNet   | 19.825  | 0.8603   | 0.1891   |
| PYDiff        | 23.304  | 0.9038   | 0.1082   |
| LLFlow        | 24.060  | 0.9100   | 0.1400   |
| **CMDiff (ours)** | **30.006** | **0.9251** | **0.1276** |

## Ablation study

The ablation study compares the full CMDiff model against its components on the
same benchmarks (baseline UNet predictor, + CLIP guidance, + Mamba predictor):

| Variant        | Description                          |
|----------------|--------------------------------------|
| baseline       | Standard UNet noise predictor        |
| + embed clip   | Adds CLIP feature guidance           |
| + embed mamba  | Adds the multi-dimension Mamba block |

Full per-metric ablation numbers are reported in the paper
([DOI: 10.1016/j.imavis.2025.105787](https://doi.org/10.1016/j.imavis.2025.105787)).
