#!/usr/bin/env python3
"""clean_labels_gtvp80.py
-----------------------------------
Utility script to ensure that all label volumes in an nnUNet labelsTr
directory contain only background (0) and GTVp (1). Voxels with value 2
(GTVn) or any other unexpected label are reset to 0.

Usage (run on server):
    conda activate nnunet
    # Example for Dataset843 (GTVp, axis25):
    python experiment_84/clean_labels_gtvp80.py \
        --dataset_dir /public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw/Dataset843_HECKTOR_GTVp_axis25/labelsTr

The script processes labels in-place. If --make_backup is passed, it keeps a
backup copy (<label_name>.nii.gz.bak) before overwriting.
"""
import argparse
from pathlib import Path
import SimpleITK as sitk
import numpy as np
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser("Clean nnUNet GTVp labels (remove label 2)")
    p.add_argument("--dataset_dir", type=Path, required=True,
                   help="Path to labelsTr directory (contains *.nii.gz)")
    p.add_argument("--make_backup", action="store_true",
                   help="Keep a .bak copy of each original label file")
    return p.parse_args()


def main():
    args = parse_args()
    label_files = sorted(list(args.dataset_dir.glob("*.nii.gz")))
    if not label_files:
        raise FileNotFoundError(f"No .nii.gz found in {args.dataset_dir}")

    n_modified = 0
    for lf in tqdm(label_files, desc="Cleaning"):
        img = sitk.ReadImage(str(lf))
        arr = sitk.GetArrayFromImage(img)
        unique_before = np.unique(arr)
        if len(unique_before) <= 2 and set(unique_before).issubset({0, 1}):
            continue  # already clean

        # Reset voxels !=1 to 0
        arr_clean = np.where(arr == 1, 1, 0).astype(arr.dtype)
        if args.make_backup:
            backup_path = lf.with_suffix(lf.suffix + ".bak")
            lf.rename(backup_path)
            out_path = lf  # keep original name for cleaned file
        else:
            out_path = lf
        img_clean = sitk.GetImageFromArray(arr_clean)
        img_clean.CopyInformation(img)
        sitk.WriteImage(img_clean, str(out_path))
        n_modified += 1
    print(f"Processed {len(label_files)} files. Modified {n_modified} containing unexpected labels.")


if __name__ == "__main__":
    main() 