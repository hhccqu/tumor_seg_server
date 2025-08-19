#!/usr/bin/env python3
"""quick_label_check.py
-----------------------------------
快速检查标签分布情况（简化版本）
"""
import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import pandas as pd
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser("快速检查标签分布")
    p.add_argument('--ct_dir', type=Path, required=True,
                   help='CT数据目录')
    p.add_argument('--label_dir', type=Path, required=True,
                   help='标签数据目录')
    p.add_argument('--output_file', type=Path, default='quick_label_check.csv',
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
        
        return {
            'has_gtvp': has_gtvp,
            'has_gtvn': has_gtvn,
            'gtvp_voxels': int(gtvp_voxels),
            'gtvn_voxels': int(gtvn_voxels),
            'unique_labels': unique_labels.tolist(),
            'success': True
        }
    except Exception as e:
        return {
            'has_gtvp': False,
            'has_gtvn': False,
            'gtvp_voxels': 0,
            'gtvn_voxels': 0,
            'unique_labels': [],
            'success': False,
            'error': str(e)
        }


def main():
    args = parse_args()
    
    print("=== 快速标签分布检查 ===")
    print(f"CT目录: {args.ct_dir}")
    print(f"标签目录: {args.label_dir}")
    
    # 获取所有CT文件
    ct_paths = sorted(list(args.ct_dir.glob('*__CT.nii.gz')))
    print(f"找到 {len(ct_paths)} 个CT文件")
    
    results = []
    missing_labels = []
    
    for ct_path in tqdm(ct_paths, desc='检查标签'):
        pid = ct_path.stem.split('__')[0]
        # 新的标签文件命名格式：{PID}.nii.gz
        label_path = args.label_dir / f'{pid}.nii.gz'
        
        if not label_path.exists():
            missing_labels.append(pid)
            continue
        
        # 分析标签
        analysis = quick_analyze_label(label_path)
        analysis['patient_id'] = pid
        
        results.append(analysis)
    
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
    
    if missing_labels:
        print(f"\n缺少标签文件的样本: {len(missing_labels)}")
        print(f"前10个: {missing_labels[:10]}")
    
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
            print(f"  {row['patient_id']}: GTVp体素数={row['gtvp_voxels']}")
    
    if len(only_gtvn) > 0:
        print(f"\n只有GTVn的样本 (前5个):")
        for _, row in only_gtvn.head().iterrows():
            print(f"  {row['patient_id']}: GTVn体素数={row['gtvn_voxels']}")
    
    print(f"\n详细结果已保存到: {args.output_file}")


if __name__ == '__main__':
    main() 