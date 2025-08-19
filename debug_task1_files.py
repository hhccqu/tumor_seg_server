#!/usr/bin/env python3
"""debug_task1_files.py
-----------------------------------
诊断TASK1数据集的实际文件结构和命名模式
"""
from pathlib import Path
import sys

def main():
    data_dir = Path("/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1")
    
    if not data_dir.exists():
        print(f"错误: 数据目录不存在: {data_dir}")
        sys.exit(1)
    
    print("=== TASK1数据集文件结构诊断 ===")
    print(f"数据目录: {data_dir}")
    
    # 检查患者文件夹
    patient_dirs = [d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    print(f"\n找到 {len(patient_dirs)} 个患者文件夹:")
    
    for i, patient_dir in enumerate(patient_dirs[:5]):  # 只检查前5个
        print(f"\n{i+1}. 患者文件夹: {patient_dir.name}")
        
        # 列出文件夹内所有文件
        files = list(patient_dir.iterdir())
        print(f"   文件数量: {len(files)}")
        
        for file in files:
            print(f"     {file.name}")
        
        # 尝试找CT文件
        ct_candidates = list(patient_dir.glob("*CT*.nii.gz"))
        print(f"   CT候选文件: {[f.name for f in ct_candidates]}")
        
        # 尝试找标签文件
        all_nii = list(patient_dir.glob("*.nii.gz"))
        label_candidates = [f for f in all_nii if 'CT' not in f.name.upper()]
        print(f"   标签候选文件: {[f.name for f in label_candidates]}")
    
    # 递归搜索所有CT文件的模式
    print(f"\n=== 递归搜索CT文件模式分析 ===")
    all_ct_files = list(data_dir.rglob("*CT*.nii.gz"))
    print(f"总共找到 {len(all_ct_files)} 个CT文件")
    
    if all_ct_files:
        print(f"\n前10个CT文件的路径和命名模式:")
        for i, ct_file in enumerate(all_ct_files[:10]):
            relative_path = ct_file.relative_to(data_dir)
            print(f"  {i+1}. {relative_path}")
            
            # 分析文件名模式
            filename = ct_file.name
            if '__CT' in filename:
                pid = filename.split('__CT')[0]
                print(f"      双下划线模式，患者ID: {pid}")
            elif '_CT' in filename:
                pid = filename.split('_CT')[0]
                print(f"      单下划线模式，患者ID: {pid}")
            else:
                print(f"      其他模式: {filename}")
    
    # 分析标签文件模式
    print(f"\n=== 标签文件模式分析 ===")
    all_label_files = list(data_dir.rglob("*.nii.gz"))
    all_label_files = [f for f in all_label_files if 'CT' not in f.name.upper()]
    print(f"找到 {len(all_label_files)} 个标签文件")
    
    if all_label_files:
        print(f"\n前10个标签文件:")
        for i, label_file in enumerate(all_label_files[:10]):
            relative_path = label_file.relative_to(data_dir)
            print(f"  {i+1}. {relative_path}")

if __name__ == '__main__':
    main() 