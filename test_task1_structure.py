#!/usr/bin/env python3
"""test_task1_structure.py
-----------------------------------
检查TASK1数据集的实际目录结构
"""
from pathlib import Path
import sys

def main():
    data_dir = Path("/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1")
    
    if not data_dir.exists():
        print(f"错误: 数据目录不存在: {data_dir}")
        sys.exit(1)
    
    print("=== TASK1数据集结构检查 ===")
    print(f"数据目录: {data_dir}")
    
    # 检查目录内容
    all_items = list(data_dir.iterdir())
    print(f"\n目录总项目数: {len(all_items)}")
    
    # 分类统计
    directories = [item for item in all_items if item.is_dir()]
    files = [item for item in all_items if item.is_file()]
    
    print(f"文件夹数量: {len(directories)}")
    print(f"文件数量: {len(files)}")
    
    # 显示前几个文件夹
    if directories:
        print(f"\n前10个文件夹:")
        for i, d in enumerate(directories[:10]):
            print(f"  {i+1}. {d.name}")
        
        # 检查第一个文件夹的内容
        if directories:
            first_dir = directories[0]
            print(f"\n第一个文件夹 '{first_dir.name}' 的内容:")
            first_dir_items = list(first_dir.iterdir())
            for item in first_dir_items:
                print(f"  {item.name}")
            
            # 检查是否有CT和标签文件
            ct_file = first_dir / f"{first_dir.name}__CT.nii.gz"
            label_file = first_dir / f"{first_dir.name}.nii.gz"
            
            print(f"\n文件检查:")
            print(f"  CT文件存在: {ct_file.exists()} ({ct_file})")
            print(f"  标签文件存在: {label_file.exists()} ({label_file})")
    
    # 显示前几个文件
    if files:
        print(f"\n前10个文件:")
        for i, f in enumerate(files[:10]):
            print(f"  {i+1}. {f.name}")
    
    # 统计CT和标签文件
    ct_files = list(data_dir.rglob("*__CT.nii.gz"))
    label_files = list(data_dir.rglob("*.nii.gz"))
    label_files = [f for f in label_files if not f.name.endswith('__CT.nii.gz')]
    
    print(f"\n文件统计:")
    print(f"  CT文件总数: {len(ct_files)}")
    print(f"  标签文件总数: {len(label_files)}")
    
    if ct_files:
        print(f"\nCT文件示例:")
        for f in ct_files[:5]:
            print(f"  {f}")
    
    if label_files:
        print(f"\n标签文件示例:")
        for f in label_files[:5]:
            print(f"  {f}")

if __name__ == '__main__':
    main() 