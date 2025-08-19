"""
Data loading and preprocessing for Swin UNETR GTVp/GTVn segmentation - Server Version
服务器版本的数据加载器
"""

import os
import glob
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold

from monai.data import CacheDataset, DataLoader as MonaiDataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandCropByPosNegLabeld,
    RandShiftIntensityd,
    RandRotate90d,
    RandScaleIntensityd,
    RandFlipd,
    ToTensord,
    AsDiscreted,
    Invertd,
    SaveImaged,
    EnsureTyped,
    RandSpatialCropd,
    SpatialPadd,
    RandAffined,
    NormalizeIntensityd,
    ThresholdIntensityd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandHistogramShiftd,
    RandAdjustContrastd,
    CenterSpatialCropd,
    MapLabelValue,
)

from swin_unetr_server_config import config


def get_data_dicts(ct_dir: str, label_dir: str, exclude_patients: List[str] = None) -> List[Dict]:
    """
    Get data dictionaries for CT images and labels
    
    Args:
        ct_dir: Directory containing CT images
        label_dir: Directory containing label images
        exclude_patients: List of patient IDs to exclude from training
        
    Returns:
        List of dictionaries with image and label paths
    """
    if exclude_patients is None:
        exclude_patients = []
    
    # 确保使用正确的路径分隔符
    ct_dir = os.path.normpath(ct_dir)
    label_dir = os.path.normpath(label_dir)
    
    ct_files = sorted(glob.glob(os.path.join(ct_dir, "*__CT.nii.gz")))
    label_files = sorted(glob.glob(os.path.join(label_dir, "*.nii.gz")))
    
    print(f"Found {len(ct_files)} CT files and {len(label_files)} label files")
    print(f"Excluding {len(exclude_patients)} patients from blacklist")
    
    # Ensure matching files
    data_dicts = []
    excluded_count = 0
    
    for ct_file in ct_files:
        ct_name = os.path.basename(ct_file)
        
        # Extract patient ID from CT filename (e.g., "MDA-274__CT.nii.gz" -> "MDA-274")
        if "__CT.nii.gz" in ct_name:
            patient_id = ct_name.replace("__CT.nii.gz", "")
            
            # 检查是否在黑名单中
            if patient_id in exclude_patients:
                excluded_count += 1
                print(f"Excluded: {patient_id} (in blacklist)")
                continue
            
            # Construct corresponding label filename
            label_name = f"{patient_id}.nii.gz"
            label_file = os.path.join(label_dir, label_name)
            
            if os.path.exists(label_file):
                data_dicts.append({
                    "image": ct_file,
                    "label": label_file,
                    "name": patient_id
                })
                print(f"Included: {ct_name} -> {label_name}")
            else:
                print(f"Warning: Label file not found for {patient_id}")
    
    print(f"Total included: {len(data_dicts)}")
    print(f"Total excluded: {excluded_count}")
    
    return data_dicts


def validate_data_dicts(data_dicts: List[Dict]) -> None:
    """
    Validate data dictionaries and print statistics
    
    Args:
        data_dicts: List of data dictionaries
    """
    if not data_dicts:
        raise ValueError("No data found!")
    
    print(f"\n=== 数据验证 ===")
    print(f"总样本数: {len(data_dicts)}")
    
    # 检查文件存在性
    missing_files = []
    for data_dict in data_dicts:
        if not os.path.exists(data_dict["image"]):
            missing_files.append(f"CT: {data_dict['image']}")
        if not os.path.exists(data_dict["label"]):
            missing_files.append(f"Label: {data_dict['label']}")
    
    if missing_files:
        print(f"警告: 发现 {len(missing_files)} 个缺失文件")
        for missing in missing_files[:5]:  # 只显示前5个
            print(f"  - {missing}")
        if len(missing_files) > 5:
            print(f"  ... 还有 {len(missing_files) - 5} 个文件")
    else:
        print("✓ 所有文件都存在")
    
    # 显示前几个样本
    print(f"\n前5个样本:")
    for i, data_dict in enumerate(data_dicts[:5]):
        print(f"  {i+1}. {data_dict['name']}: {os.path.basename(data_dict['image'])} -> {os.path.basename(data_dict['label'])}")
    
    print("=" * 50)


def convert_labels_to_gtvp_only(labels: np.ndarray) -> np.ndarray:
    """
    将标签转换为只包含GTVp的二分类标签
    原始标签: 0=背景, 1=GTVp, 2=GTVn
    转换后: 0=背景, 1=GTVp (GTVn转换为背景)
    
    Args:
        labels: 原始标签数组
        
    Returns:
        转换后的标签数组
    """
    # 创建新的标签数组
    new_labels = np.zeros_like(labels)
    
    # 只保留GTVp (标签1)
    new_labels[labels == 1] = 1
    
    # GTVn (标签2) 和背景 (标签0) 都设为0
    # 这样实现了只分割GTVp的目标
    
    return new_labels


def get_train_transforms(roi_size: Tuple[int, int, int]) -> Callable:
    """
    Get training transforms
    
    Args:
        roi_size: Size of ROI for training
        
    Returns:
        Training transforms
    """
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        # 标签转换：只保留GTVp，将GTVn转换为背景
        MapLabelValue(
            keys=["label"],
            orig_labels=[0, 1, 2],  # 原始标签
            target_labels=[0, 1, 0],  # 目标标签：背景保持0，GTVp保持1，GTVn变为0
        ),
        Spacingd(
            keys=["image", "label"],
            pixdim=config.spacing,
            mode=("bilinear", "nearest"),
        ),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=-1000,
            a_max=1000,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=roi_size,
            pos=2,  # 增加正样本比例，更关注GTVp区域
            neg=1,
            num_samples=4,
            image_key="image",
            image_threshold=0,
        ),
        RandFlipd(
            keys=["image", "label"],
            prob=config.flip_prob,
            spatial_axis=0,
        ),
        RandFlipd(
            keys=["image", "label"],
            prob=config.flip_prob,
            spatial_axis=1,
        ),
        RandFlipd(
            keys=["image", "label"],
            prob=config.flip_prob,
            spatial_axis=2,
        ),
        RandRotate90d(
            keys=["image", "label"],
            prob=0.10,
            max_k=3,
        ),
        RandShiftIntensityd(
            keys=["image"],
            offsets=0.10,
            prob=0.50,
        ),
        RandScaleIntensityd(
            keys=["image"],
            factors=0.10,
            prob=0.50,
        ),
        RandGaussianNoised(
            keys=["image"],
            prob=0.10,
            mean=0.0,
            std=0.1,
        ),
        RandGaussianSmoothd(
            keys=["image"],
            prob=0.10,
            sigma_x=(0.5, 1.5),
            sigma_y=(0.5, 1.5),
            sigma_z=(0.5, 1.5),
        ),
        RandAdjustContrastd(
            keys=["image"],
            prob=0.10,
            gamma=(0.7, 1.5),
        ),
        RandHistogramShiftd(
            keys=["image"],
            prob=0.10,
            num_control_points=10,
        ),
        ToTensord(keys=["image", "label"]),
    ])


def get_val_transforms() -> Callable:
    """
    Get validation transforms
    
    Returns:
        Validation transforms
    """
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        # 标签转换：只保留GTVp，将GTVn转换为背景
        MapLabelValue(
            keys=["label"],
            orig_labels=[0, 1, 2],  # 原始标签
            target_labels=[0, 1, 0],  # 目标标签：背景保持0，GTVp保持1，GTVn变为0
        ),
        Spacingd(
            keys=["image", "label"],
            pixdim=config.spacing,
            mode=("bilinear", "nearest"),
        ),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=-1000,
            a_max=1000,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        ToTensord(keys=["image", "label"]),
    ])


def create_data_loaders(
    data_dicts: List[Dict],
    batch_size: int,
    roi_size: Tuple[int, int, int],
    fold: int = 0,
    num_folds: int = 5
) -> Tuple[MonaiDataLoader, MonaiDataLoader]:
    """
    Create training and validation data loaders
    
    Args:
        data_dicts: List of data dictionaries
        batch_size: Batch size
        roi_size: Size of ROI
        fold: Current fold for cross-validation
        num_folds: Number of folds
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Split data into folds
    kfold = KFold(n_splits=num_folds, shuffle=True, random_state=config.seed)
    all_indices = list(range(len(data_dicts)))
    
    train_indices = []
    val_indices = []
    
    for i, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        if i == fold:
            train_indices = train_idx
            val_indices = val_idx
            break
    
    train_data = [data_dicts[i] for i in train_indices]
    val_data = [data_dicts[i] for i in val_indices]
    
    print(f"Fold {fold}: Train {len(train_data)}, Val {len(val_data)}")
    
    # Create transforms
    train_transforms = get_train_transforms(roi_size)
    val_transforms = get_val_transforms()
    
    # Create datasets
    train_ds = CacheDataset(
        data=train_data,
        transform=train_transforms,
        cache_rate=1.0,
        num_workers=4,
    )
    
    val_ds = CacheDataset(
        data=val_data,
        transform=val_transforms,
        cache_rate=1.0,
        num_workers=4,
    )
    
    # Create data loaders
    train_loader = MonaiDataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    val_loader = MonaiDataLoader(
        val_ds,
        batch_size=1,  # Validation batch size is usually 1
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    
    return train_loader, val_loader
