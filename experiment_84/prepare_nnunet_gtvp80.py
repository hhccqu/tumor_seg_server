#!/usr/bin/env python3
"""prepare_nnunet_gtvp80.py
-----------------------------------
Convert the ROI-resampled HECKTOR GTVp dataset (e.g., roi_resampled_gtvp_axis25)
to the nnUNet raw format.

The source directory is expected to have the following structure::

    /path/to/roi_resampled_gtvp_axis25/
        ct/
            CHUM-001__CT.nii.gz
            CHUM-002__CT.nii.gz
            ...
        label/
            CHUM-001__gtv.nii.gz
            CHUM-002__gtv.nii.gz
            ...

This script will create the standard nnUNet raw data layout::

    nnUNet_raw/
        Dataset<task_id>_<task_name>/
            imagesTr/
                CHUM-001_0000.nii.gz  # modality 0 (CT)
                ...
            labelsTr/
                CHUM-001.nii.gz       # segmentation mask
                ...
            dataset.json

Usage example::

    python prepare_nnunet_gtvp80.py \
        --ct_dir /public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25/ct \
        --label_dir /public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25/label \
        --task_id 843 \
        --task_name HECKTOR_GTVp_axis25 \
        --raw_data_base /public/home/lingshan/HECKTOR2025/nnUNet_raw \
        --use_symlink

"""
import argparse
import json
import shutil
from pathlib import Path


def maybe_mkdir(path: Path):
    """Create directory if it doesn't exist"""
    path.mkdir(parents=True, exist_ok=True)


def copy_or_symlink(src: Path, dst: Path, use_symlink: bool):
    """Copy **or** create a symlink from *src* to *dst*.
    Skips the operation when *dst* already exists."""
    if dst.exists():
        return
    if use_symlink:
        dst.symlink_to(src)
    else:
        shutil.copy(src, dst)


def create_dataset_json(task_dir: Path, task_name: str, training_cases):
    modality = {"0": "CT"}
    labels = {"background": 0, "GTVp": 1}

    dataset_dict = {
        "channel_names": {"0": "CT"},
        "file_ending": ".nii.gz",
        "name": task_name,
        "description": "GTVp tumour segmentation (ROI-resampled, HECKTOR2025)",
        "reference": "",
        "licence": "CC-BY-SA 4.0",
        "release": "0.0",
        "tensorImageSize": "4D",
        "modality": modality,
        "labels": labels,
        "numTraining": len(training_cases),
        "numTest": 0,
        "training": training_cases,
        "test": []
    }

    json_path = task_dir / "dataset.json"
    with open(json_path, "w") as f:
        json.dump(dataset_dict, f, indent=4)
    print(f"Saved dataset.json to {json_path}")


def parse_args():
    p = argparse.ArgumentParser("Prepare ROI-resampled GTVp dataset for nnUNet")
    p.add_argument("--ct_dir", required=True, type=Path, help="Directory containing CT volumes (*.nii.gz)")
    p.add_argument("--label_dir", required=True, type=Path, help="Directory containing label volumes (*.nii.gz)")
    p.add_argument("--task_id", required=True, type=int, help="Numeric task id, e.g. 841")
    p.add_argument("--task_name", default="HECKTOR_GTVp_margin15", help="Task name used by nnUNet (no spaces)")
    p.add_argument("--raw_data_base", required=True, type=Path, help="Base folder for nnUNet raw data (nnUNet_raw)")
    p.add_argument("--use_symlink", action="store_true", help="Use symbolic links instead of copying to save disk space")
    return p.parse_args()


def main():
    args = parse_args()

    task_dir_name = f"Dataset{args.task_id:03d}_{args.task_name}"
    task_dir = args.raw_data_base / task_dir_name
    imagesTr = task_dir / "imagesTr"
    labelsTr = task_dir / "labelsTr"

    maybe_mkdir(imagesTr)
    maybe_mkdir(labelsTr)

    ct_files = sorted([p for p in args.ct_dir.glob("*__CT.nii.gz") if p.is_file()])
    if len(ct_files) == 0:
        raise FileNotFoundError(f"No CT files found in {args.ct_dir}")

    training_cases = []
    missing_labels = []

    for ct_path in ct_files:
        pid = ct_path.stem.split("__")[0]
        label_path = args.label_dir / f"{pid}__gtv.nii.gz"

        if not label_path.exists():
            missing_labels.append(pid)
            print(f"[skip] Label file not found for pid {pid}")
            continue

        # Copy/symlink images and labels to nnUNet structure
        dst_ct = imagesTr / f"{pid}_0000.nii.gz"
        dst_label = labelsTr / f"{pid}.nii.gz"
        copy_or_symlink(ct_path, dst_ct, args.use_symlink)
        copy_or_symlink(label_path, dst_label, args.use_symlink)

        training_cases.append({
            "image": [f"./imagesTr/{dst_ct.name}"],
            "label": f"./labelsTr/{dst_label.name}"
        })

    if missing_labels:
        print(f"Warning: {len(missing_labels)} label files missing and were skipped: {missing_labels[:10]} ...")

    create_dataset_json(task_dir, args.task_name, training_cases)
    print(f"Prepared {len(training_cases)} training cases in {task_dir}")


if __name__ == "__main__":
    main() 