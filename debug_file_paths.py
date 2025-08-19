#!/usr/bin/env python3
"""调试文件路径和命名规则问题"""
import os
from pathlib import Path

def debug_file_structure():
    # 定义路径
    base_dir = Path("/public/home/lingshan/HECKTOR2025/NNUNET_729")
    ct_dir = base_dir / "nnUNet_raw/Dataset840_HECKTOR_GTVp80/imagesTr"
    gt_dir = base_dir / "nnUNet_raw/Dataset840_HECKTOR_GTVp80/labelsTr"
    pred_dir = base_dir / "nnUNet_results/Dataset840_HECKTOR_GTVp80/fold_0_val"
    
    print("=== 调试文件路径问题 ===\n")
    
    # 1. 检查目录是否存在
    print("1. 检查目录存在性:")
    print(f"CT目录存在: {ct_dir.exists()} - {ct_dir}")
    print(f"GT目录存在: {gt_dir.exists()} - {gt_dir}")
    print(f"预测目录存在: {pred_dir.exists()} - {pred_dir}")
    print()
    
    # 2. 列出预测文件
    if pred_dir.exists():
        pred_files = sorted(list(pred_dir.glob("*.nii.gz")))
        print(f"2. 预测文件数量: {len(pred_files)}")
        print("前5个预测文件:")
        for i, pf in enumerate(pred_files[:5]):
            print(f"  {i+1}. {pf.name}")
        print()
        
        # 3. 检查对应的CT和GT文件
        print("3. 检查文件匹配:")
        for i, pf in enumerate(pred_files[:3]):  # 只检查前3个
            pid = pf.stem  # 去掉.nii.gz后缀
            print(f"\n--- 病例 {i+1}: {pid} ---")
            
            # 检查CT文件的多种可能命名
            ct_patterns = [
                f"{pid}_0000.nii.gz",
                f"{pid}.nii.gz", 
                f"{pid}_CT.nii.gz",
                f"{pid}_ct.nii.gz"
            ]
            
            print("CT文件检查:")
            ct_found = False
            for pattern in ct_patterns:
                ct_path = ct_dir / pattern
                exists = ct_path.exists()
                print(f"  {pattern}: {'✓' if exists else '✗'}")
                if exists:
                    ct_found = True
            
            # 检查GT文件
            gt_patterns = [
                f"{pid}.nii.gz",
                f"{pid}_gt.nii.gz",
                f"{pid}_GT.nii.gz",
                f"{pid}_seg.nii.gz"
            ]
            
            print("GT文件检查:")
            gt_found = False
            for pattern in gt_patterns:
                gt_path = gt_dir / pattern
                exists = gt_path.exists()
                print(f"  {pattern}: {'✓' if exists else '✗'}")
                if exists:
                    gt_found = True
                    
            print(f"匹配状态: CT={'✓' if ct_found else '✗'}, GT={'✓' if gt_found else '✗'}")
    
    # 4. 列出实际存在的文件
    print("\n4. 实际文件列表:")
    if ct_dir.exists():
        ct_files = sorted(list(ct_dir.glob("*.nii.gz")))
        print(f"CT文件数量: {len(ct_files)}")
        if ct_files:
            print("前3个CT文件:")
            for f in ct_files[:3]:
                print(f"  {f.name}")
    
    if gt_dir.exists():
        gt_files = sorted(list(gt_dir.glob("*.nii.gz")))
        print(f"GT文件数量: {len(gt_files)}")
        if gt_files:
            print("前3个GT文件:")
            for f in gt_files[:3]:
                print(f"  {f.name}")

if __name__ == "__main__":
    debug_file_structure() 