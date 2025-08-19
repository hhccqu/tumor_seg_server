"""
Utility functions for Swin UNETR GTVp/GTVn segmentation - Server Version
服务器版本的工具函数
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import logging


def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_loss_function(num_classes: int, loss_name: str = "dice_ce") -> nn.Module:
    """
    Get loss function
    
    Args:
        num_classes: Number of classes
        loss_name: Name of loss function
        
    Returns:
        Loss function
    """
    if loss_name.lower() == "dice_ce":
        from monai.losses import DiceCELoss
        return DiceCELoss(
            softmax=True,
            to_onehot_y=True,
            ce_weight=torch.tensor([1.0, 2.0]).float()  # 更重视GTVp，平衡类别不平衡
        )
    elif loss_name.lower() == "dice":
        from monai.losses import DiceLoss
        return DiceLoss(
            softmax=True,
            to_onehot_y=True
        )
    elif loss_name.lower() == "ce":
        return nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, 2.0]).float()  # 更重视GTVp，平衡类别不平衡
        )
    elif loss_name.lower() == "focal":
        from monai.losses import FocalLoss
        return FocalLoss(
            gamma=2.0,
            alpha=0.25
        )
    else:
        raise ValueError(f"Unsupported loss function: {loss_name}")


class AverageMeter:
    """
    Computes and stores the average and current value
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """
    Early stopping to prevent overfitting
    """
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0, restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
    
    def __call__(self, val_score: float) -> bool:
        if self.best_score is None:
            self.best_score = val_score
            return False
        elif val_score > self.best_score + self.min_delta:
            self.best_score = val_score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
            return False


class MetricsCalculator:
    """
    Calculate various metrics for segmentation
    """
    
    @staticmethod
    def dice_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
        """
        Calculate Dice score
        
        Args:
            pred: Predicted segmentation
            target: Ground truth segmentation
            smooth: Smoothing factor
            
        Returns:
            Dice score
        """
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        dice = (2 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
        
        return dice
    
    @staticmethod
    def iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
        """
        Calculate IoU score
        
        Args:
            pred: Predicted segmentation
            target: Ground truth segmentation
            smooth: Smoothing factor
            
        Returns:
            IoU score
        """
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection
        
        iou = (intersection + smooth) / (union + smooth)
        
        return iou
    
    @staticmethod
    def hausdorff_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate Hausdorff distance (simplified version)
        
        Args:
            pred: Predicted segmentation
            target: Ground truth segmentation
            
        Returns:
            Hausdorff distance
        """
        # This is a simplified version. For accurate Hausdorff distance,
        # you would need to use a library like SimpleITK or scipy
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Calculate binary cross-entropy as a proxy
        bce = F.binary_cross_entropy_with_logits(pred_flat, target_flat.float())
        
        return bce


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    epoch: int,
    metrics: Dict[str, float],
    filepath: str
) -> None:
    """
    Save model checkpoint
    
    Args:
        model: Model to save
        optimizer: Optimizer to save
        scheduler: Scheduler to save
        epoch: Current epoch
        metrics: Training metrics
        filepath: Path to save checkpoint
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
) -> Dict:
    """
    Load model checkpoint
    
    Args:
        filepath: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into
        scheduler: Scheduler to load state into
        
    Returns:
        Checkpoint dictionary
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Checkpoint loaded from {filepath}")
    print(f"Resuming from epoch {checkpoint['epoch']}")
    
    return checkpoint


def calculate_metrics(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> Dict[str, float]:
    """
    Calculate comprehensive metrics for segmentation
    
    Args:
        pred: Predicted segmentation (B, C, H, W, D)
        target: Ground truth segmentation (B, H, W, D)
        num_classes: Number of classes
        
    Returns:
        Dictionary of metrics
    """
    # Convert predictions to probabilities
    if pred.dim() == 5:  # (B, C, H, W, D)
        probs = torch.softmax(pred, dim=1)
    else:
        probs = pred
    
    # Convert to one-hot encoding for target
    target_onehot = F.one_hot(target.long(), num_classes).permute(0, 4, 1, 2, 3).float()
    
    metrics = {}
    
    # Calculate metrics for each class (skip background)
    for class_idx in range(1, num_classes):
        class_name = f"class_{class_idx}"
        
        pred_mask = (probs[:, class_idx] > 0.5).float()
        target_mask = target_onehot[:, class_idx]
        
        # Dice score
        dice = MetricsCalculator.dice_score(pred_mask, target_mask)
        metrics[f"{class_name}_dice"] = dice.item()
        
        # IoU score
        iou = MetricsCalculator.iou_score(pred_mask, target_mask)
        metrics[f"{class_name}_iou"] = iou.item()
        
        # Hausdorff distance (simplified)
        hausdorff = MetricsCalculator.hausdorff_distance(pred_mask, target_mask)
        metrics[f"{class_name}_hausdorff"] = hausdorff.item()
    
    # Calculate average metrics
    dice_scores = [metrics[f"class_{i}_dice"] for i in range(1, num_classes)]
    iou_scores = [metrics[f"class_{i}_iou"] for i in range(1, num_classes)]
    
    metrics['mean_dice'] = np.mean(dice_scores)
    metrics['mean_iou'] = np.mean(iou_scores)
    
    return metrics


def log_metrics(logger: logging.Logger, metrics: Dict[str, float], prefix: str = "") -> None:
    """
    Log metrics to logger
    
    Args:
        logger: Logger instance
        metrics: Metrics dictionary
        prefix: Prefix for log messages
    """
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"{prefix}{key}: {value:.4f}")
        else:
            logger.info(f"{prefix}{key}: {value}")


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """
    Get current learning rate
    
    Args:
        optimizer: Optimizer
        
    Returns:
        Current learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0
