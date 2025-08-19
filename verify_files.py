#!/usr/bin/env python3
"""验证文件是否匹配"""
from pathlib import Path

def verify_files(pred_dir, ct_dir, gt_dir):
    pred_dir = Path(pred_dir)
    ct_dir = Path(ct_dir)
    gt_dir = Path(gt_dir)
    
    pred_files = sorted(list(pred_dir.glob("*.nii.gz")))
    print(f"找到 {len(pred_files)} 个预测文件")
    
    matched = 0
    for pf in pred_files[:5]:  # 检查前5个
        pid = pf.stem
        ct_path = ct_dir / f"{pid}_0000.nii.gz"
        gt_path = gt_dir / f"{pid}.nii.gz"
        
        ct_exists = ct_path.exists()
        gt_exists = gt_path.exists()
        
        print(f"{pid}: CT={'✓' if ct_exists else '✗'} GT={'✓' if gt_exists else '✗'}")
        if ct_exists and gt_exists:
            matched += 1
    
    print(f"匹配成功: {matched}/5")

if __name__ == "__main__":
    # 替换为您在服务器上找到的实际路径
    verify_files(
        "/path/to/predictions", 
        "/path/to/imagesTr",
        "/path/to/labelsTr"
    ) 