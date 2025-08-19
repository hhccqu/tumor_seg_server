import json
from pathlib import Path
import numpy as np

def load_validation_results(fold_dir):
    """加载验证集结果"""
    val_dir = Path(fold_dir) / "validation_raw"
    summary_file = val_dir / "summary.json"
    
    if not summary_file.exists():
        print(f"找不到验证结果文件: {summary_file}")
        return
        
    with open(summary_file) as f:
        results = json.load(f)
    
    print(f"\n验证集结果:")
    print(f"平均 Dice: {results.get('foreground_mean', {}).get('Dice', 'N/A')}")
    print(f"GTVp Dice: {results.get('1', {}).get('Dice', 'N/A')}")
    
    # 加载每个样本的结果
    metrics_per_case = val_dir / "per_case_foreground_metrics.json"
    if metrics_per_case.exists():
        with open(metrics_per_case) as f:
            case_results = json.load(f)
        dice_scores = [case["1"]["Dice"] for case in case_results.values()]
        print(f"\n每个样本的 Dice 统计:")
        print(f"最小值: {np.min(dice_scores):.4f}")
        print(f"最大值: {np.max(dice_scores):.4f}")
        print(f"中位数: {np.median(dice_scores):.4f}")
        print(f"平均值: {np.mean(dice_scores):.4f}")
        print(f"标准差: {np.std(dice_scores):.4f}")

if __name__ == "__main__":
    base_dir = "/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results/Dataset729_HECKTOR_GTVp/nnUNetTrainer__nnUNetPlans__3d_fullres"
    
    for fold in range(5):
        print(f"\n===== Fold {fold} =====")
        fold_dir = Path(base_dir) / f"fold_{fold}"
        load_validation_results(fold_dir) 