#!/usr/bin/env python3
"""roi_resample_gtvp_only.py
-----------------------------------
Crop CT & label volumes based ONLY on GTVp (label value 1), add margin, resample.
This version specifically ignores GTVn (label value 2) when calculating ROI.

Typical usage:
python roi_resample_gtvp_only.py \
  --ct_dir /path/to/ct \
  --label_dir /path/to/label \
  --output_dir /path/to/out \
  --target_spacing 1 1 1 \
  --margin_mm 20 20 20

Outputs:
  <output_dir>/ct/{PID}__CT.nii.gz
  <output_dir>/label/{PID}__gtv.nii.gz
  <output_dir>/bounding_boxes.csv
"""
import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import pandas as pd
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser("Crop & resample by GTVp ONLY bounding box")
    p.add_argument('--ct_dir', type=Path, required=True,
                   help='Directory with CT volumes (PID__CT.nii.gz)')
    p.add_argument('--label_dir', type=Path, required=True,
                   help='Directory with label volumes (PID__gtv.nii.gz)')
    p.add_argument('--output_dir', type=Path, required=True,
                   help='Output root')
    p.add_argument('--target_spacing', type=float, nargs=3, default=[1.0, 1.0, 1.0],
                   help='Output spacing (mm)')
    p.add_argument('--margin_mm', type=float, nargs=3, default=[20.0, 20.0, 20.0],
                    help='Fixed margin added to bounding box in mm (x y z). Ignored if target_tumor_fraction is set.')
    p.add_argument('--margin_ratio', type=float, default=None,
                    help='Dynamic margin as a ratio of tumour bbox size per axis (per-side). Example: 0.2 means each axis adds 20% of bbox size per side. Ignored if target_tumor_fraction is set.')
    p.add_argument('--target_tumor_fraction', type=float, default=None,
                    help='Target fraction of tumour volume within cropped volume, e.g., 0.7. Computes per-axis margin so that tumour_volume/crop_volume ≈ fraction.')
    p.add_argument('--visualize', action='store_true', help='Save mid-slice overlay png')
    return p.parse_args()


def physical_bbox_gtvp_only(mask_sitk: sitk.Image):
    """Return bounding box (physical coords) of GTVp ONLY (label value 1).
    Returns (x1, y1, z1, x2, y2, z2) in mm space.
    """
    arr = sitk.GetArrayFromImage(mask_sitk)
    # Only consider GTVp (label value 1), ignore GTVn (label value 2)
    coords = np.argwhere(arr == 1)
    if coords.size == 0:
        return None
    # coords in z,y,x order; convert to x,y,z index arrays
    z_min, y_min, x_min = coords.min(axis=0)
    z_max, y_max, x_max = coords.max(axis=0)
    # convert index to physical
    origin = np.array(mask_sitk.GetOrigin())
    spacing = np.array(mask_sitk.GetSpacing())
    # sitk index order is x,y,z when using TransformIndexToPhysicalPoint
    # but our coords are z,y,x ⇒ need to reorder
    x1 = origin[0] + x_min * spacing[0]
    y1 = origin[1] + y_min * spacing[1]
    z1 = origin[2] + z_min * spacing[2]
    x2 = origin[0] + (x_max + 1) * spacing[0]
    y2 = origin[1] + (y_max + 1) * spacing[1]
    z2 = origin[2] + (z_max + 1) * spacing[2]
    return np.array([x1, y1, z1, x2, y2, z2])


def expand_bbox(bbox_mm, margin_mm):
    """Expand bbox (6,) by margin_mm (3,), keeping same order."""
    x1, y1, z1, x2, y2, z2 = bbox_mm
    mx, my, mz = margin_mm
    return np.array([x1 - mx, y1 - my, z1 - mz, x2 + mx, y2 + my, z2 + mz])


## Removed min-size enforcement; bbox will only be expanded by provided margin.


def clamp_bbox(bbox_mm, img: sitk.Image):
    """Clamp bbox to image bounds."""
    origin = np.array(img.GetOrigin())
    spacing = np.array(img.GetSpacing())
    size = np.array(img.GetSize())  # x,y,z voxel counts
    phys_max = origin + spacing * size
    x1, y1, z1, x2, y2, z2 = bbox_mm
    x1 = max(origin[0], x1)
    y1 = max(origin[1], y1)
    z1 = max(origin[2], z1)
    x2 = min(phys_max[0], x2)
    y2 = min(phys_max[1], y2)
    z2 = min(phys_max[2], z2)
    return np.array([x1, y1, z1, x2, y2, z2])


def crop_and_resample(ct_img, label_img, bbox_mm, target_spacing):
    """Return cropped & resampled CT and label images."""
    # Convert bbox to sitk RegionOfInterest in index coords
    origin = np.array(ct_img.GetOrigin())
    spacing = np.array(ct_img.GetSpacing())
    start = ((bbox_mm[:3] - origin) / spacing).astype(int)
    end = ((bbox_mm[3:] - origin) / spacing).astype(int)
    size = end - start
    roi_filter = sitk.RegionOfInterest(ct_img, size.tolist(), start.tolist())
    ct_crop = roi_filter
    label_crop = sitk.RegionOfInterest(label_img, size.tolist(), start.tolist())

    # Resample
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetOutputDirection(ct_crop.GetDirection())
    resampler.SetOutputOrigin(ct_crop.GetOrigin())
    new_size = np.ceil(np.array(ct_crop.GetSize()) * spacing / target_spacing).astype(int)
    resampler.SetSize(new_size.tolist())

    resampler.SetInterpolator(sitk.sitkBSpline)
    ct_resampled = resampler.Execute(ct_crop)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    label_resampled = resampler.Execute(label_crop)
    return ct_resampled, label_resampled


def save_visualization(ct_img, label_img, out_png):
    arr = sitk.GetArrayFromImage(ct_img)
    lbl = sitk.GetArrayFromImage(label_img)
    z_mid = arr.shape[0] // 2
    plt.figure(figsize=(6,3))
    plt.subplot(1,2,1)
    plt.imshow(arr[z_mid], cmap='gray')
    plt.axis('off')
    plt.title('CT')
    plt.subplot(1,2,2)
    plt.imshow(arr[z_mid], cmap='gray')
    mask = lbl[z_mid] > 0
    if np.any(mask):
        plt.imshow(np.ma.masked_where(~mask, lbl[z_mid]), cmap='jet', alpha=0.5)
    plt.axis('off')
    plt.title('Overlay')
    plt.tight_layout()
    plt.savefig(out_png, dpi=100)
    plt.close()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ct_out = args.output_dir / 'ct'
    lbl_out = args.output_dir / 'label'
    vis_out = args.output_dir / 'visualizations'
    ct_out.mkdir(exist_ok=True)
    lbl_out.mkdir(exist_ok=True)
    if args.visualize:
        vis_out.mkdir(exist_ok=True)

    # 检查是否是TASK1数据集结构（每个患者一个文件夹）
    patient_dirs = [d for d in args.ct_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    if patient_dirs:
        # TASK1数据集结构：每个患者一个文件夹
        print(f"检测到TASK1数据集结构，找到 {len(patient_dirs)} 个患者文件夹")
        ct_paths = []
        for patient_dir in patient_dirs:
            pid = patient_dir.name
            ct_file = patient_dir / f'{pid}__CT.nii.gz'
            if ct_file.exists():
                ct_paths.append(ct_file)
            else:
                print(f"警告: 在 {patient_dir} 中未找到 {pid}__CT.nii.gz")
    else:
        # 原始结构：所有文件在同一目录
        print("检测到原始数据集结构")
        ct_paths = sorted(list(args.ct_dir.glob('*__CT.nii.gz')))
    
    print(f"找到 {len(ct_paths)} 个CT文件")
    
    # 如果没有找到CT文件，尝试使用递归搜索
    if len(ct_paths) == 0:
        print("尝试递归搜索CT文件...")
        ct_paths = sorted(list(args.ct_dir.rglob('*__CT.nii.gz')))
        print(f"递归搜索找到 {len(ct_paths)} 个CT文件")
    
    results = []
    for ct_path in tqdm(ct_paths, desc='Processing'):
        if patient_dirs:
            # TASK1结构：标签文件在患者文件夹中
            pid = ct_path.parent.name
            lbl_path = ct_path.parent / f'{pid}.nii.gz'
        else:
            # 原始结构：标签文件在标签目录中
            pid = ct_path.stem.split('__')[0]
            lbl_path = args.label_dir / f'{pid}__gtv.nii.gz'
        
        if not lbl_path.exists():
            print(f'[skip] label not found for {pid} at {lbl_path}')
            continue
        ct_img = sitk.ReadImage(str(ct_path))
        lbl_img = sitk.ReadImage(str(lbl_path))

        # Check label content
        label_array = sitk.GetArrayFromImage(lbl_img)
        unique_labels = np.unique(label_array)
        print(f'{pid}: Found labels {unique_labels}')

        bbox = physical_bbox_gtvp_only(lbl_img)
        if bbox is None:
            print(f'[skip] no GTVp found for {pid}')
            continue
        # 动态 margin 计算：优先 target_tumor_fraction，其次 margin_ratio，最后固定 margin_mm
        size_mm = np.array([bbox[3]-bbox[0], bbox[4]-bbox[1], bbox[5]-bbox[2]], dtype=float)
        if args.target_tumor_fraction is not None and 0 < args.target_tumor_fraction < 1:
            k = ( (1.0/args.target_tumor_fraction)**(1.0/3.0) - 1.0 ) / 2.0
            margin_vec = size_mm * k
            print(f"使用 target_tumor_fraction={args.target_tumor_fraction:.3f} 计算margin，每轴比例 k={k:.4f}，margin(mm)={margin_vec.round(3)}")
        elif args.margin_ratio is not None and args.margin_ratio >= 0:
            margin_vec = size_mm * args.margin_ratio
            print(f"使用 margin_ratio={args.margin_ratio:.3f} 计算margin，margin(mm)={margin_vec.round(3)}")
        else:
            margin_vec = np.array(args.margin_mm, dtype=float)
            print(f"使用固定margin_mm={margin_vec}")
        bbox = expand_bbox(bbox, margin_vec)
        bbox = clamp_bbox(bbox, ct_img)

        ct_res, lbl_res = crop_and_resample(ct_img, lbl_img, bbox, args.target_spacing)

        out_ct = ct_out / f'{pid}__CT.nii.gz'
        out_lbl = lbl_out / f'{pid}__gtv.nii.gz'
        sitk.WriteImage(ct_res, str(out_ct))
        sitk.WriteImage(lbl_res, str(out_lbl))

        if args.visualize:
            save_visualization(ct_res, lbl_res, vis_out / f'{pid}.png')

        results.append({
            'patient_id': pid,
            'bbox_x1': bbox[0], 'bbox_y1': bbox[1], 'bbox_z1': bbox[2],
            'bbox_x2': bbox[3], 'bbox_y2': bbox[4], 'bbox_z2': bbox[5],
            'ct_size': list(ct_res.GetSize())
        })

    if results:
        pd.DataFrame(results).to_csv(args.output_dir / 'bounding_boxes.csv', index=False)
        print(f'Saved {len(results)} cases to {args.output_dir}')
    else:
        print('No cases processed')


if __name__ == '__main__':
    main() 