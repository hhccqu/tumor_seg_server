#!/usr/bin/env python3
"""visualize_val_pred_gtvp80.py
-----------------------------------
Generate quick 2-D overlays (mid-slice) comparing nnUNet predictions
with ground-truth labels for validation cases of Dataset840.

Outputs `<out_dir>/<pid>.png` side-by-side CT / GT / PRED.

Example usage:
    conda activate nnunet
    python experiment_84/visualize_val_pred_gtvp80.py \
        --ct_dir   nnUNet_raw/Dataset840_HECKTOR_GTVp80/imagesTr \
        --gt_dir   nnUNet_raw/Dataset840_HECKTOR_GTVp80/labelsTr \
        --pred_dir nnUNet_results/Dataset840_HECKTOR_GTVp80/fold_0_val \
        --out_dir  visualizations_val_fold0
"""
import argparse
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser("Visualize validation predictions (GTVp)")
    p.add_argument("--ct_dir", type=Path, required=True, help="imagesTr directory (CT)")
    p.add_argument("--gt_dir", type=Path, required=True, help="labelsTr directory (GT)")
    p.add_argument("--pred_dir", type=Path, required=True, help="predictions directory (*.nii.gz)")
    p.add_argument("--out_dir", type=Path, default=Path("vis_val_pred"), help="Where to save PNGs")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(list(args.pred_dir.glob("*.nii.gz")))
    if not pred_files:
        raise FileNotFoundError(f"No predictions found in {args.pred_dir}")

    for pf in tqdm(pred_files, desc="Visualizing"):
        # Path.stem 只去掉最后一层扩展名 (.gz)，对于 .nii.gz 文件会留下 '.nii'，因此需手动去掉双重扩展名
        pid = pf.name.replace(".nii.gz", "")
        ct_path = args.ct_dir / f"{pid}_0000.nii.gz"
        gt_path = args.gt_dir / f"{pid}.nii.gz"
        if not (ct_path.exists() and gt_path.exists()):
            print(f"Skipping {pid}: missing CT or GT")
            continue

        ct = sitk.ReadImage(str(ct_path))
        gt = sitk.ReadImage(str(gt_path))
        pred = sitk.ReadImage(str(pf))

        ct_arr = sitk.GetArrayFromImage(ct)
        gt_arr = sitk.GetArrayFromImage(gt)
        pred_arr = sitk.GetArrayFromImage(pred)

        z = ct_arr.shape[0] // 2  # middle slice

        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        axes[0].imshow(ct_arr[z], cmap="gray"); axes[0].set_title("CT"); axes[0].axis("off")
        axes[1].imshow(ct_arr[z], cmap="gray")
        axes[1].imshow(np.ma.masked_where(gt_arr[z]==0, gt_arr[z]), cmap="jet", alpha=0.5)
        axes[1].set_title("Ground Truth"); axes[1].axis("off")
        axes[2].imshow(ct_arr[z], cmap="gray")
        axes[2].imshow(np.ma.masked_where(pred_arr[z]==0, pred_arr[z]), cmap="jet", alpha=0.5)
        axes[2].set_title("Prediction"); axes[2].axis("off")
        fig.tight_layout()
        fig.savefig(args.out_dir / f"{pid}.png", dpi=100)
        plt.close(fig)

    print(f"Saved overlays to {args.out_dir}")


if __name__ == "__main__":
    main() 