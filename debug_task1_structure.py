#!/usr/bin/env python3
"""debug_task1_structure.py
-----------------------------------
详细检查TASK1数据集的结构
"""
from pathlib import Path
import sys

def main():
    data_dir = Path("/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1")
    
    if not data_dir.exists():
        print(f"错误: 数据目录不存在: {data_dir}")
        sys.exit(1)
    
    print("=== TASK1数据集结构详细检查 ===")
    print(f"数据目录: {data_dir}")
    
    # 检查目录内容
    all_items = list(data_dir.iterdir())
    print(f"\n目录总项目数: {len(all_items)}")
    
    # 分类统计
    directories = [item for item in all_items if item.is_dir()]
    files = [item for item in all_items if item.is_file()]
    
    print(f"文件夹数量: {len(directories)}")
    print(f"文件数量: {len(files)}")
    
    # 显示所有文件夹
    if directories:
        print(f"\n所有文件夹:")
        for i, d in enumerate(directories):
            print(f"  {i+1}. {d.name}")
        
        # 检查前几个文件夹的内容
        print(f"\n前5个文件夹的详细内容:")
        for i, d in enumerate(directories[:5]):
            print(f"\n{i+1}. 文件夹: {d.name}")
            dir_items = list(d.iterdir())
            print(f"   项目数: {len(dir_items)}")
            for item in dir_items:
                print(f"     {item.name}")
            
            # 检查是否有CT和标签文件
            ct_file = d / f"{d.name}__CT.nii.gz"
            label_file = d / f"{d.name}.nii.gz"
            
            print(f"   文件检查:")
            print(f"     CT文件存在: {ct_file.exists()} ({ct_file})")
            print(f"     标签文件存在: {label_file.exists()} ({label_file})")
    
    # 显示所有文件
    if files:
        print(f"\n所有文件:")
        for i, f in enumerate(files):
            print(f"  {i+1}. {f.name}")
    
    # 递归搜索CT和标签文件
    print(f"\n=== 递归搜索结果 ===")
    ct_files = list(data_dir.rglob("*__CT.nii.gz"))
    label_files = list(data_dir.rglob("*.nii.gz"))
    label_files = [f for f in label_files if not f.name.endswith('__CT.nii.gz')]
    
    print(f"CT文件总数: {len(ct_files)}")
    print(f"标签文件总数: {len(label_files)}")
    
    if ct_files:
        print(f"\nCT文件示例 (前10个):")
        for f in ct_files[:10]:
            print(f"  {f}")
    
    if label_files:
        print(f"\n标签文件示例 (前10个):")
        for f in label_files[:10]:
            print(f"  {f}")
    
    # 检查患者ID匹配
    print(f"\n=== 患者ID匹配检查 ===")
    ct_pids = set()
    label_pids = set()
    
    for ct_file in ct_files:
        # 从路径中提取患者ID
        if ct_file.parent.name != "TASK1":
            ct_pids.add(ct_file.parent.name)
        else:
            # 如果CT文件直接在TASK1目录下
            ct_pids.add(ct_file.stem.split('__')[0])
    
    for label_file in label_files:
        # 从路径中提取患者ID
        if label_file.parent.name != "TASK1":
            label_pids.add(label_file.parent.name)
        else:
            # 如果标签文件直接在TASK1目录下
            label_pids.add(label_file.stem)
    
    print(f"CT文件中的患者ID数量: {len(ct_pids)}")
    print(f"标签文件中的患者ID数量: {len(label_pids)}")
    
    # 检查匹配情况
    matched_pids = ct_pids.intersection(label_pids)
    ct_only_pids = ct_pids - label_pids
    label_only_pids = label_pids - ct_pids
    
    print(f"匹配的患者ID数量: {len(matched_pids)}")
    print(f"只有CT的患者ID数量: {len(ct_only_pids)}")
    print(f"只有标签的患者ID数量: {len(label_only_pids)}")
    
    if matched_pids:
        print(f"\n匹配的患者ID示例 (前10个):")
        for pid in sorted(list(matched_pids))[:10]:
            print(f"  {pid}")
    
    if ct_only_pids:
        print(f"\n只有CT的患者ID示例 (前10个):")
        for pid in sorted(list(ct_only_pids))[:10]:
            print(f"  {pid}")
    
    if label_only_pids:
        print(f"\n只有标签的患者ID示例 (前10个):")
        for pid in sorted(list(label_only_pids))[:10]:
            print(f"  {pid}")

if __name__ == '__main__':
    main() 