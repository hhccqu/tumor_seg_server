#!/usr/bin/env python3
"""quick_label_check_task1.py
-----------------------------------
快速检查TASK1原始数据集中标签分布情况
文件命名格式：
- CT: {PID}__CT.nii.gz
- 标签: {PID}.nii.gz
"""
import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import pandas as pd
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser("快速检查TASK1标签分布")
    p.add_argument('--data_dir', type=Path, required=True,
                   help='数据目录（包含CT和标签文件）')
    p.add_argument('--output_file', type=Path, default='quick_label_check_task1.csv',
                   help='输出CSV文件')
    return p.parse_args()


def quick_analyze_label(label_path):
    """快速分析标签文件"""
    try:
        label_img = sitk.ReadImage(str(label_path))
        label_array = sitk.GetArrayFromImage(label_img)
        unique_labels = np.unique(label_array)
        
        # 检查标签1和标签2是否存在
        has_gtvp = 1 in unique_labels
        has_gtvn = 2 in unique_labels
        
        # 统计体素数量
        gtvp_voxels = np.sum(label_array == 1) if has_gtvp else 0
        gtvn_voxels = np.sum(label_array == 2) if has_gtvn else 0
        
        # 计算体积
        spacing = label_img.GetSpacing()
        gtvp_volume = gtvp_voxels * np.prod(spacing) if has_gtvp else 0
        gtvn_volume = gtvn_voxels * np.prod(spacing) if has_gtvn else 0
        
        return {
            'has_gtvp': has_gtvp,
            'has_gtvn': has_gtvn,
            'gtvp_voxels': int(gtvp_voxels),
            'gtvn_voxels': int(gtvn_voxels),
            'gtvp_volume_mm3': float(gtvp_volume),
            'gtvn_volume_mm3': float(gtvn_volume),
            'unique_labels': unique_labels.tolist(),
            'image_size': label_img.GetSize(),
            'spacing': label_img.GetSpacing(),
            'success': True
        }
    except Exception as e:
        return {
            'has_gtvp': False,
            'has_gtvn': False,
            'gtvp_voxels': 0,
            'gtvn_voxels': 0,
            'gtvp_volume_mm3': 0,
            'gtvn_volume_mm3': 0,
            'unique_labels': [],
            'image_size': None,
            'spacing': None,
            'success': False,
            'error': str(e)
        }


def main():
    args = parse_args()
    
    print("=== TASK1快速标签分布检查 ===")
    print(f"数据目录: {args.data_dir}")
    
    # 检查是否是TASK1数据集结构（每个患者一个文件夹）
    patient_dirs = [d for d in args.data_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    if patient_dirs:
        # TASK1数据集结构：每个患者一个文件夹
        print(f"检测到TASK1数据集结构，找到 {len(patient_dirs)} 个患者文件夹")
        ct_paths = []
        label_paths = []
        for patient_dir in patient_dirs:
            pid = patient_dir.name
            ct_file = patient_dir / f'{pid}__CT.nii.gz'
            label_file = patient_dir / f'{pid}.nii.gz'
            if ct_file.exists():
                ct_paths.append(ct_file)
            if label_file.exists():
                label_paths.append(label_file)
    else:
        # 原始结构：所有文件在同一目录
        print("检测到原始数据集结构")
        ct_paths = sorted(list(args.data_dir.glob('*__CT.nii.gz')))
        label_paths = sorted(list(args.data_dir.glob('*.nii.gz')))
        # 过滤掉CT文件，只保留标签文件
        label_paths = [p for p in label_paths if not p.name.endswith('__CT.nii.gz')]
    
    print(f"找到 {len(ct_paths)} 个CT文件")
    print(f"找到 {len(label_paths)} 个标签文件")
    
    # 创建PID到标签路径的映射
    label_map = {}
    for label_path in label_paths:
        if patient_dirs:
            pid = label_path.parent.name  # 从文件夹名获取PID
        else:
            pid = label_path.stem  # 标签文件名就是PID
        label_map[pid] = label_path
    
    results = []
    missing_labels = []
    ct_only = []
    
    for ct_path in tqdm(ct_paths, desc='检查标签'):
        if patient_dirs:
            pid = ct_path.parent.name  # 从文件夹名获取PID
        else:
            pid = ct_path.stem.split('__')[0]
        
        if pid not in label_map:
            missing_labels.append(pid)
            continue
        
        label_path = label_map[pid]
        
        # 分析标签
        analysis = quick_analyze_label(label_path)
        analysis['patient_id'] = pid
        analysis['ct_path'] = str(ct_path)
        analysis['label_path'] = str(label_path)
        
        results.append(analysis)
    
    # 检查只有标签没有CT的情况
    ct_pids = {ct_path.stem.split('__')[0] for ct_path in ct_paths}
    label_only = [pid for pid in label_map.keys() if pid not in ct_pids]
    
    # 创建DataFrame并保存
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output_file, index=False)
    
    # 统计结果
    total_samples = len(results_df)
    gtvp_count = results_df['has_gtvp'].sum()
    gtvn_count = results_df['has_gtvn'].sum()
    both_count = ((results_df['has_gtvp']) & (results_df['has_gtvn'])).sum()
    neither_count = ((~results_df['has_gtvp']) & (~results_df['has_gtvn'])).sum()
    
    print("\n=== 检查结果 ===")
    print(f"总样本数: {total_samples}")
    print(f"GTVp存在样本数: {gtvp_count} ({gtvp_count/total_samples*100:.1f}%)")
    print(f"GTVn存在样本数: {gtvn_count} ({gtvn_count/total_samples*100:.1f}%)")
    print(f"GTVp+GTVn都存在样本数: {both_count} ({both_count/total_samples*100:.1f}%)")
    print(f"只有GTVp样本数: {gtvp_count - both_count}")
    print(f"只有GTVn样本数: {gtvn_count - both_count}")
    print(f"无标签样本数: {neither_count}")
    
    # 文件匹配情况
    print(f"\n=== 文件匹配情况 ===")
    print(f"CT文件数量: {len(ct_paths)}")
    print(f"标签文件数量: {len(label_paths)}")
    print(f"匹配的样本数: {len(results)}")
    print(f"只有CT没有标签的样本: {len(missing_labels)}")
    print(f"只有标签没有CT的样本: {len(label_only)}")
    
    if missing_labels:
        print(f"\n只有CT没有标签的样本 (前10个):")
        for pid in missing_labels[:10]:
            print(f"  {pid}")
    
    if label_only:
        print(f"\n只有标签没有CT的样本 (前10个):")
        for pid in label_only[:10]:
            print(f"  {pid}")
    
    # 显示一些异常情况
    error_cases = results_df[~results_df['success']]
    if len(error_cases) > 0:
        print(f"\n处理出错的样本: {len(error_cases)}")
        for _, row in error_cases.iterrows():
            print(f"  {row['patient_id']}: {row.get('error', 'Unknown error')}")
    
    # 显示一些只有GTVp或只有GTVn的样本
    only_gtvp = results_df[(results_df['has_gtvp']) & (~results_df['has_gtvn'])]
    only_gtvn = results_df[(~results_df['has_gtvp']) & (results_df['has_gtvn'])]
    
    if len(only_gtvp) > 0:
        print(f"\n只有GTVp的样本 (前5个):")
        for _, row in only_gtvp.head().iterrows():
            print(f"  {row['patient_id']}: GTVp体素数={row['gtvp_voxels']}, 体积={row['gtvp_volume_mm3']:.1f}mm³")
    
    if len(only_gtvn) > 0:
        print(f"\n只有GTVn的样本 (前5个):")
        for _, row in only_gtvn.head().iterrows():
            print(f"  {row['patient_id']}: GTVn体素数={row['gtvn_voxels']}, 体积={row['gtvn_volume_mm3']:.1f}mm³")
    
    # 体积统计
    if len(results_df) > 0:
        gtvp_volumes = results_df[results_df['has_gtvp']]['gtvp_volume_mm3'].values
        gtvn_volumes = results_df[results_df['has_gtvn']]['gtvn_volume_mm3'].values
        
        if len(gtvp_volumes) > 0:
            print(f"\nGTVp体积统计:")
            print(f"  平均体积: {np.mean(gtvp_volumes):.1f} mm³")
            print(f"  体积范围: {np.min(gtvp_volumes):.1f} - {np.max(gtvp_volumes):.1f} mm³")
        
        if len(gtvn_volumes) > 0:
            print(f"\nGTVn体积统计:")
            print(f"  平均体积: {np.mean(gtvn_volumes):.1f} mm³")
            print(f"  体积范围: {np.min(gtvn_volumes):.1f} - {np.max(gtvn_volumes):.1f} mm³")
    
    print(f"\n详细结果已保存到: {args.output_file}")


if __name__ == '__main__':
    main() 