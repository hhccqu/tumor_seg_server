#!/usr/bin/env python3
"""check_label_distribution.py
-----------------------------------
检查原始数据集中每个样本的标签分布情况
统计GTVp（标签1）和GTVn（标签2）的存在情况

Usage:
python check_label_distribution.py \
  --ct_dir /public/home/lingshan/HECKTOR2025/halfbody_resampled/ct \
  --label_dir /public/home/lingshan/HECKTOR2025/halfbody_resampled/label \
  --output_dir /public/home/lingshan/HECKTOR2025/label_analysis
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
import seaborn as sns


def parse_args():
    p = argparse.ArgumentParser("检查标签分布情况")
    p.add_argument('--ct_dir', type=Path, required=True,
                   help='CT数据目录')
    p.add_argument('--label_dir', type=Path, required=True,
                   help='标签数据目录')
    p.add_argument('--output_dir', type=Path, required=True,
                   help='输出目录')
    return p.parse_args()


def analyze_label_content(label_path):
    """分析单个标签文件的内容"""
    try:
        label_img = sitk.ReadImage(str(label_path))
        label_array = sitk.GetArrayFromImage(label_img)
        
        # 获取所有唯一标签值
        unique_labels = np.unique(label_array)
        
        # 统计各标签的体素数量
        label_stats = {}
        for label in unique_labels:
            if label > 0:  # 只统计非背景标签
                voxel_count = np.sum(label_array == label)
                volume_mm3 = voxel_count * np.prod(label_img.GetSpacing())
                label_stats[label] = {
                    'voxel_count': int(voxel_count),
                    'volume_mm3': float(volume_mm3),
                    'exists': True
                }
        
        # 检查标签1和标签2是否存在
        has_gtvp = 1 in unique_labels
        has_gtvn = 2 in unique_labels
        
        return {
            'unique_labels': unique_labels.tolist(),
            'has_gtvp': has_gtvp,
            'has_gtvn': has_gtvn,
            'label_stats': label_stats,
            'image_size': label_img.GetSize(),
            'spacing': label_img.GetSpacing(),
            'success': True
        }
    except Exception as e:
        return {
            'unique_labels': [],
            'has_gtvp': False,
            'has_gtvn': False,
            'label_stats': {},
            'image_size': None,
            'spacing': None,
            'success': False,
            'error': str(e)
        }


def create_visualizations(results_df, output_dir):
    """创建可视化图表"""
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 标签存在情况统计
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # GTVp和GTVn存在情况
    gtvp_count = results_df['has_gtvp'].sum()
    gtvn_count = results_df['has_gtvn'].sum()
    both_count = ((results_df['has_gtvp']) & (results_df['has_gtvn'])).sum()
    neither_count = ((~results_df['has_gtvp']) & (~results_df['has_gtvn'])).sum()
    
    labels = ['只有GTVp', '只有GTVn', 'GTVp+GTVn', '无标签']
    sizes = [gtvp_count - both_count, gtvn_count - both_count, both_count, neither_count]
    colors = ['#ff7f0e', '#2ca02c', '#d62728', '#7f7f7f']
    
    axes[0, 0].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    axes[0, 0].set_title('标签分布情况')
    
    # 柱状图
    categories = ['GTVp存在', 'GTVn存在', 'GTVp+GTVn都存在']
    counts = [gtvp_count, gtvn_count, both_count]
    bars = axes[0, 1].bar(categories, counts, color=['#ff7f0e', '#2ca02c', '#d62728'])
    axes[0, 1].set_title('标签存在统计')
    axes[0, 1].set_ylabel('样本数量')
    for bar, count in zip(bars, counts):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                       str(count), ha='center', va='bottom')
    
    # 2. 体积分布
    gtvp_volumes = []
    gtvn_volumes = []
    
    for _, row in results_df.iterrows():
        if row['has_gtvp'] and 1 in row['label_stats']:
            gtvp_volumes.append(row['label_stats'][1]['volume_mm3'])
        if row['has_gtvn'] and 2 in row['label_stats']:
            gtvn_volumes.append(row['label_stats'][2]['volume_mm3'])
    
    if gtvp_volumes:
        axes[1, 0].hist(gtvp_volumes, bins=20, alpha=0.7, color='#ff7f0e', label='GTVp')
        axes[1, 0].set_title('GTVp体积分布')
        axes[1, 0].set_xlabel('体积 (mm³)')
        axes[1, 0].set_ylabel('样本数量')
        axes[1, 0].legend()
    
    if gtvn_volumes:
        axes[1, 1].hist(gtvn_volumes, bins=20, alpha=0.7, color='#2ca02c', label='GTVn')
        axes[1, 1].set_title('GTVn体积分布')
        axes[1, 1].set_xlabel('体积 (mm³)')
        axes[1, 1].set_ylabel('样本数量')
        axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'label_distribution_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 详细统计表格
    summary_stats = {
        '总样本数': len(results_df),
        'GTVp存在样本数': gtvp_count,
        'GTVn存在样本数': gtvn_count,
        'GTVp+GTVn都存在样本数': both_count,
        '只有GTVp样本数': gtvp_count - both_count,
        '只有GTVn样本数': gtvn_count - both_count,
        '无标签样本数': neither_count,
        'GTVp存在比例': f"{gtvp_count/len(results_df)*100:.1f}%",
        'GTVn存在比例': f"{gtvn_count/len(results_df)*100:.1f}%",
        'GTVp+GTVn都存在比例': f"{both_count/len(results_df)*100:.1f}%"
    }
    
    if gtvp_volumes:
        summary_stats.update({
            'GTVp平均体积(mm³)': f"{np.mean(gtvp_volumes):.1f}",
            'GTVp体积标准差(mm³)': f"{np.std(gtvp_volumes):.1f}",
            'GTVp最小体积(mm³)': f"{np.min(gtvp_volumes):.1f}",
            'GTVp最大体积(mm³)': f"{np.max(gtvp_volumes):.1f}"
        })
    
    if gtvn_volumes:
        summary_stats.update({
            'GTVn平均体积(mm³)': f"{np.mean(gtvn_volumes):.1f}",
            'GTVn体积标准差(mm³)': f"{np.std(gtvn_volumes):.1f}",
            'GTVn最小体积(mm³)': f"{np.min(gtvn_volumes):.1f}",
            'GTVn最大体积(mm³)': f"{np.max(gtvn_volumes):.1f}"
        })
    
    # 保存统计摘要
    with open(output_dir / 'summary_statistics.txt', 'w', encoding='utf-8') as f:
        f.write("=== 标签分布统计摘要 ===\n\n")
        for key, value in summary_stats.items():
            f.write(f"{key}: {value}\n")
    
    return summary_stats


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== 开始检查标签分布 ===")
    print(f"CT目录: {args.ct_dir}")
    print(f"标签目录: {args.label_dir}")
    print(f"输出目录: {args.output_dir}")
    
    # 获取所有CT文件
    ct_paths = sorted(list(args.ct_dir.glob('*__CT.nii.gz')))
    print(f"找到 {len(ct_paths)} 个CT文件")
    
    # 获取所有标签文件
    label_paths = sorted(list(args.label_dir.glob('*.nii.gz')))
    # 过滤掉CT文件，只保留标签文件
    label_paths = [p for p in label_paths if not p.name.endswith('__CT.nii.gz')]
    print(f"找到 {len(label_paths)} 个标签文件")
    
    results = []
    missing_labels = []
    error_cases = []
    
    for ct_path in tqdm(ct_paths, desc='分析标签'):
        pid = ct_path.stem.split('__')[0]
        # 新的标签文件命名格式：{PID}.nii.gz
        label_path = args.label_dir / f'{pid}.nii.gz'
        
        if not label_path.exists():
            missing_labels.append(pid)
            continue
        
        # 分析标签内容
        analysis = analyze_label_content(label_path)
        analysis['patient_id'] = pid
        analysis['ct_path'] = str(ct_path)
        analysis['label_path'] = str(label_path)
        
        if not analysis['success']:
            error_cases.append(pid)
        
        results.append(analysis)
    
    # 创建DataFrame
    results_df = pd.DataFrame(results)
    
    # 保存详细结果
    detailed_results = []
    for _, row in results_df.iterrows():
        detailed_row = {
            'patient_id': row['patient_id'],
            'has_gtvp': row['has_gtvp'],
            'has_gtvn': row['has_gtvn'],
            'unique_labels': str(row['unique_labels']),
            'success': row['success']
        }
        
        # 添加标签统计信息
        if row['success'] and row['label_stats']:
            for label, stats in row['label_stats'].items():
                detailed_row[f'label_{label}_voxels'] = stats['voxel_count']
                detailed_row[f'label_{label}_volume_mm3'] = stats['volume_mm3']
        
        detailed_results.append(detailed_row)
    
    detailed_df = pd.DataFrame(detailed_results)
    detailed_df.to_csv(args.output_dir / 'detailed_label_analysis.csv', index=False)
    
    # 创建可视化
    summary_stats = create_visualizations(results_df, args.output_dir)
    
    # 输出统计结果
    print("\n=== 分析结果 ===")
    print(f"总样本数: {len(results_df)}")
    print(f"GTVp存在样本数: {summary_stats['GTVp存在样本数']}")
    print(f"GTVn存在样本数: {summary_stats['GTVn存在样本数']}")
    print(f"GTVp+GTVn都存在样本数: {summary_stats['GTVp+GTVn都存在样本数']}")
    print(f"只有GTVp样本数: {summary_stats['只有GTVp样本数']}")
    print(f"只有GTVn样本数: {summary_stats['只有GTVn样本数']}")
    print(f"无标签样本数: {summary_stats['无标签样本数']}")
    
    if missing_labels:
        print(f"\n缺少标签文件的样本: {len(missing_labels)}")
        print(f"前10个: {missing_labels[:10]}")
    
    if error_cases:
        print(f"\n处理出错的样本: {len(error_cases)}")
        print(f"前10个: {error_cases[:10]}")
    
    print(f"\n结果已保存到: {args.output_dir}")
    print("- detailed_label_analysis.csv: 详细分析结果")
    print("- label_distribution_analysis.png: 可视化图表")
    print("- summary_statistics.txt: 统计摘要")


if __name__ == '__main__':
    main() 