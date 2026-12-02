#!/usr/bin/env python3
"""
Evaluate a set of restored (enhanced) images against ground-truth images
using PSNR, SSIM and LPIPS.

This is the metric script used to produce the quantitative results reported
in the CMDiff paper (see docs/RESULTS.md).

Example
-------
    python evaluation/evaluate_metrics.py \
        --gt        ./Test/LOLv2/Norm \
        --pred      ./Test/LOLv2/ours \
        --out       ./results_lolv2.txt

Requirements
------------
    pip install opencv-python scikit-image lpips torch
"""

import argparse
import os

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from tqdm import tqdm


def is_image_file(name: str) -> bool:
    return name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))


def load_image(path: str) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB).astype(np.float32)
    return img / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(description="PSNR / SSIM / LPIPS evaluator")
    parser.add_argument("--gt", required=True, help="ground-truth image folder")
    parser.add_argument("--pred", required=True, help="restored image folder")
    parser.add_argument("--out", default="results.txt", help="output results file")
    parser.add_argument("--lpips-net", default="alex", choices=["alex", "vgg"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    gt_files = sorted(f for f in os.listdir(args.gt) if is_image_file(f))
    pred_files = sorted(f for f in os.listdir(args.pred) if is_image_file(f))
    assert len(gt_files) == len(pred_files), (
        f"Folder sizes do not match: gt={len(gt_files)}, pred={len(pred_files)}"
    )

    lpips_fn = lpips.LPIPS(net=args.lpips_net, verbose=False).to(args.device)

    psnr_list, ssim_list, lpips_list = [], [], []
    for gt_name, pred_name in tqdm(list(zip(gt_files, pred_files)), desc="evaluating"):
        gt = load_image(os.path.join(args.gt, gt_name))
        pred = load_image(os.path.join(args.pred, pred_name))

        psnr_list.append(compare_psnr(gt, pred, data_range=1.0))
        ssim_list.append(compare_ssim(gt, pred, data_range=1.0, channel_axis=2))

        gt_t = lpips.im2tensor(lpips.load_image(os.path.join(args.gt, gt_name))).to(args.device)
        pred_t = lpips.im2tensor(lpips.load_image(os.path.join(args.pred, pred_name))).to(args.device)
        with torch.no_grad():
            lpips_list.append(float(lpips_fn(gt_t, pred_t).item()))

    n = len(psnr_list)
    mean_psnr = sum(psnr_list) / n
    mean_ssim = sum(ssim_list) / n
    mean_lpips = sum(lpips_list) / n

    summary = (
        f"Images: {n}\n"
        f"PSNR : {mean_psnr:.4f}\n"
        f"SSIM : {mean_ssim:.4f}\n"
        f"LPIPS: {mean_lpips:.4f}\n"
    )
    print(summary)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(summary)


if __name__ == "__main__":
    main()
