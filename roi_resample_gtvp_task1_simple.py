#!/usr/bin/env python3
"""roi_resample_gtvp_task1_simple.py
-----------------------------------
简化的ROI重采样脚本，专门处理TASK1数据集
基于GTVp（标签值1）进行ROI裁剪和重采样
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
    p = argparse.ArgumentParser("TASK1数据集ROI重采样")
    p.add_argument('--data_dir', type=Path, required=True,
                   help='TASK1数据目录')
    p.add_argument('--output_dir', type=Path, required=True,
                   help='输出目录')
    p.add_argument('--target_spacing', type=float, nargs=3, default=[1.0, 1.0, 1.0],
                   help='目标体素间距 (mm)')
    p.add_argument('--margin_mm', type=float, nargs=3, default=[20.0, 20.0, 20.0],
                   help='边界框边距 (mm)')
    p.add_argument('--min_size_mm', type=float, nargs=3, default=[80.0, 80.0, 80.0],
                   help='最小尺寸限制 (mm)')
    p.add_argument('--visualize', action='store_true', help='生成可视化图像')
    return p.parse_args()


def physical_bbox_gtvp_only(mask_sitk: sitk.Image):
    """返回GTVp（标签值1）的物理坐标边界框"""
    arr = sitk.GetArrayFromImage(mask_sitk)
    # 只考虑GTVp（标签值1），忽略GTVn（标签值2）
    coords = np.argwhere(arr == 1)
    if coords.size == 0:
        return None
    
    # 坐标在z,y,x顺序；转换为x,y,z索引数组
    z_min, y_min, x_min = coords.min(axis=0)
    z_max, y_max, x_max = coords.max(axis=0)
    
    # 转换为物理坐标
    origin = np.array(mask_sitk.GetOrigin())
    spacing = np.array(mask_sitk.GetSpacing())
    
    x1 = origin[0] + x_min * spacing[0]
    y1 = origin[1] + y_min * spacing[1]
    z1 = origin[2] + z_min * spacing[2]
    x2 = origin[0] + (x_max + 1) * spacing[0]
    y2 = origin[1] + (y_max + 1) * spacing[1]
    z2 = origin[2] + (z_max + 1) * spacing[2]
    
    return np.array([x1, y1, z1, x2, y2, z2])


def expand_bbox(bbox_mm, margin_mm):
    """扩展边界框"""
    x1, y1, z1, x2, y2, z2 = bbox_mm
    mx, my, mz = margin_mm
    return np.array([x1 - mx, y1 - my, z1 - mz, x2 + mx, y2 + my, z2 + mz])


def ensure_min_size(bbox_mm, min_size_mm):
    """确保边界框不小于最小尺寸"""
    x1, y1, z1, x2, y2, z2 = bbox_mm
    size = np.array([x2 - x1, y2 - y1, z2 - z1])
    delta = np.maximum(0, min_size_mm - size)
    
    # 对称扩展
    x1 -= delta[0] / 2
    x2 += delta[0] / 2
    y1 -= delta[1] / 2
    y2 += delta[1] / 2
    z1 -= delta[2] / 2
    z2 += delta[2] / 2
    
    return np.array([x1, y1, z1, x2, y2, z2])


def clamp_bbox(bbox_mm, img: sitk.Image):
    """限制边界框在图像范围内"""
    origin = np.array(img.GetOrigin())
    spacing = np.array(img.GetSpacing())
    size = np.array(img.GetSize())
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
    """裁剪和重采样"""
    # 转换边界框为索引坐标
    origin = np.array(ct_img.GetOrigin())
    spacing = np.array(ct_img.GetSpacing())
    start = ((bbox_mm[:3] - origin) / spacing).astype(int)
    end = ((bbox_mm[3:] - origin) / spacing).astype(int)
    size = end - start
    
    # 裁剪
    ct_crop = sitk.RegionOfInterest(ct_img, size.tolist(), start.tolist())
    label_crop = sitk.RegionOfInterest(label_img, size.tolist(), start.tolist())
    
    # 重采样
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetOutputDirection(ct_crop.GetDirection())
    resampler.SetOutputOrigin(ct_crop.GetOrigin())
    new_size = np.ceil(np.array(ct_crop.GetSize()) * spacing / target_spacing).astype(int)
    resampler.SetSize(new_size.tolist())
    
    # CT使用BSpline插值，标签使用最近邻插值
    resampler.SetInterpolator(sitk.sitkBSpline)
    ct_resampled = resampler.Execute(ct_crop)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    label_resampled = resampler.Execute(label_crop)
    
    return ct_resampled, label_resampled


def save_visualization(ct_img, label_img, out_png):
    """保存可视化图像"""
    arr = sitk.GetArrayFromImage(ct_img)
    lbl = sitk.GetArrayFromImage(label_img)
    z_mid = arr.shape[0] // 2
    
    plt.figure(figsize=(6, 3))
    plt.subplot(1, 2, 1)
    plt.imshow(arr[z_mid], cmap='gray')
    plt.axis('off')
    plt.title('CT')
    
    plt.subplot(1, 2, 2)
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
    
    print("=== TASK1数据集ROI重采样 ===")
    print(f"数据目录: {args.data_dir}")
    print(f"输出目录: {args.output_dir}")
    
    # 递归搜索所有CT文件
    ct_files = sorted(list(args.data_dir.rglob("*__CT.nii.gz")))
    print(f"找到 {len(ct_files)} 个CT文件")
    
    if len(ct_files) == 0:
        print("错误: 未找到CT文件")
        return
    
    results = []
    processed_count = 0
    skipped_count = 0
    
    for ct_path in tqdm(ct_files, desc='处理'):
        # 从路径中提取患者ID
        if ct_path.parent.name != "TASK1":
            pid = ct_path.parent.name
        else:
            pid = ct_path.stem.split('__')[0]
        
        # 查找对应的标签文件
        if ct_path.parent.name != "TASK1":
            # 标签文件在同一文件夹中
            label_path = ct_path.parent / f'{pid}.nii.gz'
        else:
            # 标签文件在同一目录中
            label_path = args.data_dir / f'{pid}.nii.gz'
        
        if not label_path.exists():
            print(f'[skip] 标签文件未找到: {pid} at {label_path}')
            skipped_count += 1
            continue
        
        try:
            # 读取图像
            ct_img = sitk.ReadImage(str(ct_path))
            label_img = sitk.ReadImage(str(label_path))
            
            # 检查标签内容
            label_array = sitk.GetArrayFromImage(label_img)
            unique_labels = np.unique(label_array)
            
            # 计算GTVp边界框
            bbox = physical_bbox_gtvp_only(label_img)
            if bbox is None:
                print(f'[skip] 未找到GTVp: {pid}')
                skipped_count += 1
                continue
            
            # 扩展边界框
            bbox = expand_bbox(bbox, args.margin_mm)
            bbox = ensure_min_size(bbox, args.min_size_mm)
            bbox = clamp_bbox(bbox, ct_img)
            
            # 裁剪和重采样
            ct_res, label_res = crop_and_resample(ct_img, label_img, bbox, args.target_spacing)
            
            # 保存结果
            out_ct = ct_out / f'{pid}__CT.nii.gz'
            out_label = lbl_out / f'{pid}__gtv.nii.gz'
            sitk.WriteImage(ct_res, str(out_ct))
            sitk.WriteImage(label_res, str(out_label))
            
            # 生成可视化
            if args.visualize:
                vis_path = vis_out / f'{pid}.png'
                save_visualization(ct_res, label_res, vis_path)
            
            # 记录结果
            results.append({
                'patient_id': pid,
                'bbox_x1': bbox[0], 'bbox_y1': bbox[1], 'bbox_z1': bbox[2],
                'bbox_x2': bbox[3], 'bbox_y2': bbox[4], 'bbox_z2': bbox[5],
                'ct_size': list(ct_res.GetSize()),
                'unique_labels': unique_labels.tolist()
            })
            
            processed_count += 1
            
        except Exception as e:
            print(f'[error] 处理失败 {pid}: {str(e)}')
            skipped_count += 1
            continue
    
    # 保存结果
    if results:
        df = pd.DataFrame(results)
        df.to_csv(args.output_dir / 'bounding_boxes.csv', index=False)
        print(f"\n处理完成!")
        print(f"成功处理: {processed_count} 个样本")
        print(f"跳过: {skipped_count} 个样本")
        print(f"结果保存在: {args.output_dir}")
    else:
        print("没有成功处理任何样本")


if __name__ == '__main__':
    main() 