import argparse
import os
import shutil
import json
import csv
from pathlib import Path


def maybe_mkdir(path: Path):
    """Create directory if it doesn't exist"""
    path.mkdir(parents=True, exist_ok=True)


def copy_or_symlink(src: Path, dst: Path, use_symlink: bool):
    if dst.exists():
        return
    if use_symlink:
        dst.symlink_to(src)
    else:
        shutil.copy(src, dst)


def create_dataset_json(task_dir: Path, task_name: str, training_cases):
    # 更新：添加先验图作为第二个模态
    modality = {
        "0": "CT",
        "1": "GTVp_prior"  # 新增先验图模态
    }
    labels = {
        "background": 0,
        "GTVp": 1
    }

    channel_names = {
        "0": "CT",
        "1": "GTVp_prior"
    }

    dataset_dict = {
        "channel_names": channel_names,
        "file_ending": ".nii.gz",
        "name": task_name,
        "description": "GTVp tumour segmentation with location prior (HECKTOR2025)",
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
    with open(json_path, 'w') as f:
        json.dump(dataset_dict, f, indent=4)
    print(f"Saved dataset.json to {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare HECKTOR dataset for nnUNet training")
    parser.add_argument('--ct_dir', required=True, type=Path, help='Directory containing CT volumes')
    parser.add_argument('--label_dir', required=True, type=Path, help='Directory containing label volumes')
    # prior maps directory and side lookup
    parser.add_argument('--prior_dir', required=True, type=Path, help='Directory containing prior maps')
    parser.add_argument('--side_csv', required=True, type=Path, help='CSV mapping PID to side (left/middle/right)')
    parser.add_argument('--task_id', required=True, type=int, help='Numeric task id, e.g. 729')
    parser.add_argument('--task_name', default='HECKTOR_GTVp_prior', help='Task name used by nnUNet (no spaces)')
    parser.add_argument('--raw_data_base', required=True, type=Path, help='Base folder for nnUNet raw data (nnUNet_raw)')
    parser.add_argument('--use_symlink', action='store_true', help='Use symbolic links instead of copying to save space')
    args = parser.parse_args()

    task_dir_name = f"Dataset{args.task_id:03d}_{args.task_name}"
    task_dir = args.raw_data_base / task_dir_name
    imagesTr = task_dir / "imagesTr"
    labelsTr = task_dir / "labelsTr"

    maybe_mkdir(imagesTr)
    maybe_mkdir(labelsTr)

    ct_files = sorted([p for p in args.ct_dir.glob('*.nii*') if p.is_file()])
    if len(ct_files) == 0:
        raise FileNotFoundError(f"No CT files found in {args.ct_dir}")

    training_cases = []
    # 读取 side lookup
    side_map = {}
    with open(args.side_csv, newline='') as f_csv:
        reader = csv.reader(f_csv)
        header = next(reader, None)  # skip header if present
        for row in reader:
            if len(row) >= 2:
                side_map[row[0]] = row[1]

    missing_files = []

    for ct_path in ct_files:
        # 从 CHUM-001__CT.nii.gz 提取 CHUM-001 作为病人ID
        pid = ct_path.name.split('__')[0]
        
        # 获取对应的标签和按 side 选择的先验图
        label_path = args.label_dir / f"{pid}__gtv.nii.gz"
        side = side_map.get(pid, "middle")
        prior_path = args.prior_dir / f"prior_{side}.nii.gz"

        # 检查文件是否都存在
        if not label_path.exists() or not prior_path.exists():
            missing_files.append(pid)
            print(f"找不到文件: label={not label_path.exists()}, prior={not prior_path.exists()}")
            continue

        # 复制CT（模态0）
        dst_ct = imagesTr / f"{pid}_0000.nii.gz"
        copy_or_symlink(ct_path, dst_ct, args.use_symlink)

        # 复制先验图（模态1）
        dst_prior = imagesTr / f"{pid}_0001.nii.gz"
        copy_or_symlink(prior_path, dst_prior, args.use_symlink)

        # 复制标签
        dst_label = labelsTr / f"{pid}.nii.gz"
        copy_or_symlink(label_path, dst_label, args.use_symlink)

        training_cases.append({
            "image": [
                f"./imagesTr/{dst_ct.name}",
                f"./imagesTr/{dst_prior.name}"
            ],
            "label": f"./labelsTr/{dst_label.name}"
        })

    if missing_files:
        print(f"Warning: {len(missing_files)} cases missing files and were skipped: {missing_files[:10]} ...")

    create_dataset_json(task_dir, args.task_name, training_cases)
    print(f"Prepared {len(training_cases)} training cases in {task_dir}")


if __name__ == '__main__':
    main() 