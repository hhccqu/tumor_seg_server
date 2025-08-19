"""
Configuration file for Swin UNETR GTVp/GTVn segmentation - Server Version
适用于服务器环境的配置文件
"""

import os
from dataclasses import dataclass
from typing import Tuple, List, Optional

@dataclass
class Config:
    # Random seed for reproducibility
    seed: int = 42

    # Device settings
    device: str = "cuda"  # 会自动回退到CPU如果CUDA不可用

    # Experiment settings
    project_name: str = "swin-unetr-hecktor-server"
    experiment_name: str = "task1-gtvp-only"  # 只分割GTVp
    num_folds: int = 5

    # Weights & Biases settings
    use_wandb: bool = False
    wandb_project: str = "swin-unetr-hecktor-server"
    wandb_entity: str = None
    
    # 服务器数据路径 - 使用ROI重采样后的数据
    data_dir: str = "/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25"
    ct_dir: str = "/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25/ct"
    label_dir: str = "/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25/label"
    
    # 服务器输出目录
    output_dir: str = "/public/home/lingshan/HECKTOR2025/swin_unetr_server/outputs"
    model_dir: str = "/public/home/lingshan/HECKTOR2025/swin_unetr_server/models"
    log_dir: str = "/public/home/lingshan/HECKTOR2025/swin_unetr_server/logs"
    
    # Data settings - 适用于ROI重采样后的数据
    roi_size: Tuple[int, int, int] = (128, 128, 128)
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    num_classes: int = 2  # Background=0, GTVp=1 (只分割GTVp)
    
    # Model settings - 优化配置
    model_name: str = "swin_unetr"
    img_size: Tuple[int, int, int] = (128, 128, 128)
    in_channels: int = 1
    out_channels: int = 2
    depths: Tuple[int, int, int, int] = (2, 2, 6, 2)
    num_heads: Tuple[int, int, int, int] = (3, 6, 12, 24)
    feature_size: int = 48
    norm_name: str = "instance"
    drop_rate: float = 0.1
    attn_drop_rate: float = 0.1
    dropout_path_rate: float = 0.1
    normalize: bool = True
    use_checkpoint: bool = True
    spatial_dims: int = 3
    
    # Pretrained model settings
    pretrained: bool = False
    pretrained_path: str = None

    # Training settings - 服务器优化
    batch_size: int = 2  # 服务器GPU内存更大，可以增加batch size
    num_epochs: int = 1000
    learning_rate: float = 5e-5
    weight_decay: float = 1e-5
    max_grad_norm: float = 1.0
    clear_cache_interval: int = 5
    gradient_accumulation_steps: int = 1

    # Optimizer settings
    optimizer: str = "AdamW"
    scheduler: str = "cosine"
    warmup_epochs: int = 50
    min_lr: float = 1e-6

    # Data augmentation settings
    aug_prob: float = 0.5
    rotate_range: Tuple[float, float, float] = (-0.2, 0.2, -0.2)
    scale_range: Tuple[float, float] = (0.9, 1.1)
    flip_prob: float = 0.5

    # Mixed precision training
    amp: bool = True
    use_amp: bool = True
    
    # Validation settings
    val_interval: int = 5
    save_interval: int = 50

    # Multi-GPU settings
    distributed: bool = False
    dist_url: str = "tcp://localhost:23456"
    dist_backend: str = "nccl"

    # Logging settings
    log_interval: int = 10

    # Memory optimization
    empty_cache: bool = True
    
    # 问题患者黑名单 - 从notes.md中获取
    problematic_patients: List[str] = None
    
    def __post_init__(self):
        # 初始化问题患者黑名单
        if self.problematic_patients is None:
            self.problematic_patients = {
                'CHUM-013', 'CHUM-035', 'CHUM-040', 'CHUM-054', 'CHUM-065',
                'CHUP-035', 'CHUP-036', 'CHUP-037', 'CHUP-038', 'CHUP-039',
                'CHUP-040', 'CHUP-041', 'CHUP-042', 'CHUP-043', 'CHUP-044',
                'CHUP-046', 'CHUP-047', 'CHUP-048', 'CHUP-049', 'CHUP-050',
                'CHUP-051', 'CHUP-052', 'CHUP-053', 'CHUP-054', 'CHUP-055',
                'CHUP-056', 'CHUP-057', 'CHUP-058', 'CHUP-059', 'CHUP-060',
                'CHUP-061', 'CHUP-062', 'CHUP-063', 'CHUP-064', 'CHUP-065',
                'CHUP-066', 'CHUP-067', 'CHUP-068', 'CHUP-069', 'CHUP-070',
                'CHUP-071', 'CHUP-072', 'CHUP-073', 'CHUP-074', 'CHUP-075',
                'CHUS-101', 'HMR-001', 'HMR-012', 'HMR-013', 'HMR-028',
                'MDA-001', 'MDA-003', 'MDA-004', 'MDA-005', 'MDA-006',
                'MDA-007', 'MDA-029', 'MDA-030', 'MDA-032', 'MDA-034',
                'MDA-035', 'MDA-036', 'MDA-048', 'MDA-052', 'MDA-055',
                'MDA-056', 'MDA-057', 'MDA-059', 'MDA-063', 'MDA-067',
                'MDA-072', 'MDA-074', 'MDA-075', 'MDA-086', 'MDA-087',
                'MDA-092', 'MDA-097', 'MDA-101', 'MDA-102', 'MDA-103',
                'MDA-108', 'MDA-109', 'MDA-111', 'MDA-117', 'MDA-120',
                'MDA-122', 'MDA-123', 'MDA-144', 'MDA-153', 'MDA-157',
                'MDA-161', 'MDA-163', 'MDA-164', 'MDA-170', 'MDA-175',
                'MDA-178', 'MDA-188', 'MDA-190', 'MDA-194', 'MDA-200',
                'MDA-221', 'MDA-222', 'MDA-223', 'MDA-226', 'MDA-227',
                'MDA-228', 'MDA-229', 'MDA-230', 'MDA-235', 'MDA-236',
                'MDA-239', 'MDA-244', 'MDA-246', 'MDA-248', 'MDA-249',
                'MDA-251', 'MDA-257', 'MDA-258', 'MDA-261', 'MDA-264',
                'MDA-265', 'MDA-268', 'MDA-275', 'MDA-276', 'MDA-277',
                'MDA-278', 'MDA-279', 'MDA-280', 'MDA-281', 'MDA-282',
                'MDA-283', 'MDA-284', 'MDA-285', 'MDA-286', 'MDA-287',
                'MDA-288', 'MDA-289', 'MDA-290', 'MDA-291', 'MDA-292',
                'MDA-293', 'MDA-294', 'MDA-295', 'MDA-296', 'MDA-297',
                'MDA-298', 'MDA-299', 'MDA-301', 'MDA-302', 'MDA-303',
                'MDA-304', 'MDA-305', 'MDA-306', 'MDA-307', 'MDA-308',
                'MDA-309', 'MDA-311', 'MDA-312', 'MDA-313', 'MDA-314',
                'MDA-315', 'MDA-316', 'MDA-317', 'MDA-318', 'MDA-319',
                'MDA-320', 'MDA-321', 'MDA-322', 'MDA-323', 'MDA-324',
                'MDA-325', 'MDA-326', 'MDA-327', 'MDA-328', 'MDA-329',
                'MDA-330', 'MDA-331', 'MDA-332', 'MDA-333', 'MDA-334',
                'MDA-335', 'MDA-336', 'MDA-337', 'MDA-338', 'MDA-339'
            }


# 创建全局配置实例
config = Config()
