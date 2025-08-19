#!/usr/bin/env python3
"""
Main training script for Swin UNETR GTVp/GTVn segmentation - Server Version
服务器版本的Swin UNETR训练脚本
"""

import os
import sys
import time
import argparse
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Optional imports with fallbacks
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    SummaryWriter = None
    TENSORBOARD_AVAILABLE = False
    print("Warning: TensorBoard not available. Install with: pip install tensorboard")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False
    print("Warning: Weights & Biases not available. Install with: pip install wandb")

# 导入配置和其他模块
from swin_unetr_server_config import config
from swin_unetr_server_data_loader import get_data_dicts, create_data_loaders, validate_data_dicts
from swin_unetr_server_model import create_model, print_model_info
from swin_unetr_server_utils import (
    set_seed, get_loss_function, MetricsCalculator, 
    AverageMeter, EarlyStopping, save_checkpoint, load_checkpoint
)


def setup_logging(log_dir: str) -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        log_dir: directory to save logs
        
    Returns:
        logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # Create handlers
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"training_{timestamp}.log")
    )
    console_handler = logging.StreamHandler()
    
    # Create formatters
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def create_optimizer(model: nn.Module, optimizer_name: str = "adamw") -> optim.Optimizer:
    """
    Create optimizer
    
    Args:
        model: model to optimize
        optimizer_name: name of optimizer
        
    Returns:
        optimizer instance
    """
    if optimizer_name.lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    elif optimizer_name.lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    elif optimizer_name.lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=0.9,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    
    return optimizer


def create_scheduler(optimizer: optim.Optimizer, scheduler_name: str = "cosine") -> Optional[optim.lr_scheduler._LRScheduler]:
    """
    Create learning rate scheduler
    
    Args:
        optimizer: optimizer instance
        scheduler_name: name of scheduler
        
    Returns:
        scheduler instance or None
    """
    if scheduler_name.lower() == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.num_epochs,
            eta_min=config.min_lr
        )
    elif scheduler_name.lower() == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=100,
            gamma=0.1
        )
    elif scheduler_name.lower() == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=20,
            min_lr=config.min_lr
        )
    else:
        scheduler = None
    
    return scheduler


def train_epoch(
    model: nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    criterion,
    device: str,
    epoch: int,
    logger: logging.Logger,
    scaler=None
) -> Dict[str, float]:
    """
    Train for one epoch
    
    Args:
        model: model to train
        train_loader: training data loader
        optimizer: optimizer
        criterion: loss function
        device: device to train on
        epoch: current epoch
        logger: logger instance
        scaler: gradient scaler for mixed precision
        
    Returns:
        Dictionary with training metrics
    """
    model.train()
    
    # Metrics
    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()
    
    # Progress tracking
    num_batches = len(train_loader)
    
    for batch_idx, batch_data in enumerate(train_loader):
        # Move data to device
        images = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)
        
        # Forward pass
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            # Convert outputs to probabilities
            probs = torch.softmax(outputs, dim=1)
            
            # Calculate Dice and IoU for GTVp only (class 1)
            pred_mask = (probs[:, 1] > 0.5).float()  # GTVp class
            true_mask = (labels == 1).float()
            
            # Dice score for GTVp
            intersection = (pred_mask * true_mask).sum()
            union = pred_mask.sum() + true_mask.sum()
            dice = (2 * intersection) / (union + 1e-8)
            
            # IoU score for GTVp
            iou = intersection / (union - intersection + 1e-8)
            
            avg_dice = dice.item()
            avg_iou = iou.item()
        
        # Update meters
        loss_meter.update(loss.item(), images.size(0))
        dice_meter.update(avg_dice, images.size(0))
        iou_meter.update(avg_iou, images.size(0))
        
        # Log progress
        if batch_idx % config.log_interval == 0:
            logger.info(
                f"Epoch [{epoch}/{config.num_epochs}] "
                f"Batch [{batch_idx}/{num_batches}] "
                f"Loss: {loss_meter.avg:.4f} "
                f"Dice: {dice_meter.avg:.4f} "
                f"IoU: {iou_meter.avg:.4f}"
            )
        
        # Clear cache periodically
        if batch_idx % config.clear_cache_interval == 0 and config.empty_cache:
            torch.cuda.empty_cache()
    
    return {
        'loss': loss_meter.avg,
        'dice': dice_meter.avg,
        'iou': iou_meter.avg
    }


def validate_epoch(
    model: nn.Module,
    val_loader,
    criterion,
    device: str,
    epoch: int,
    logger: logging.Logger
) -> Dict[str, float]:
    """
    Validate for one epoch
    
    Args:
        model: model to validate
        val_loader: validation data loader
        criterion: loss function
        device: device to validate on
        epoch: current epoch
        logger: logger instance
        
    Returns:
        Dictionary with validation metrics
    """
    model.eval()
    
    # Metrics
    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()
    
    with torch.no_grad():
        for batch_data in val_loader:
            # Move data to device
            images = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Calculate metrics for GTVp only (class 1)
            probs = torch.softmax(outputs, dim=1)
            
            pred_mask = (probs[:, 1] > 0.5).float()  # GTVp class
            true_mask = (labels == 1).float()
            
            # Dice score for GTVp
            intersection = (pred_mask * true_mask).sum()
            union = pred_mask.sum() + true_mask.sum()
            dice = (2 * intersection) / (union + 1e-8)
            
            # IoU score for GTVp
            iou = intersection / (union - intersection + 1e-8)
            
            avg_dice = dice.item()
            avg_iou = iou.item()
            
            # Update meters
            loss_meter.update(loss.item(), images.size(0))
            dice_meter.update(avg_dice, images.size(0))
            iou_meter.update(avg_iou, images.size(0))
    
    logger.info(
        f"Validation Epoch [{epoch}/{config.num_epochs}] "
        f"Loss: {loss_meter.avg:.4f} "
        f"Dice: {dice_meter.avg:.4f} "
        f"IoU: {iou_meter.avg:.4f}"
    )
    
    return {
        'loss': loss_meter.avg,
        'dice': dice_meter.avg,
        'iou': iou_meter.avg
    }


def main():
    """
    Main training function
    """
    # Parse arguments
    parser = argparse.ArgumentParser(description="Swin UNETR Training")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")
    parser.add_argument("--fold", type=int, default=0, help="Fold number for cross-validation")
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(config.log_dir)
    logger.info("Starting Swin UNETR training on server")
    logger.info(f"Configuration: {config}")
    
    # Set random seed
    set_seed(config.seed)
    
    # Setup device
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.model_dir, exist_ok=True)
    
    # Get data
    logger.info("Loading data...")
    data_dicts = get_data_dicts(config.ct_dir, config.label_dir, config.problematic_patients)
    logger.info(f"Loaded {len(data_dicts)} samples")
    
    # Validate data
    validate_data_dicts(data_dicts)
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        data_dicts, 
        config.batch_size, 
        config.roi_size,
        fold=args.fold,
        num_folds=config.num_folds
    )
    logger.info(f"Created data loaders - Train: {len(train_loader)}, Val: {len(val_loader)}")
    
    # Create model
    logger.info("Creating model...")
    model = create_model(config)
    model = model.to(device)
    print_model_info(model, config)
    
    # Create loss function
    criterion = get_loss_function(config.num_classes)
    
    # Create optimizer
    optimizer = create_optimizer(model, config.optimizer)
    
    # Create scheduler
    scheduler = create_scheduler(optimizer, config.scheduler)
    
    # Create gradient scaler for mixed precision
    scaler = torch.cuda.amp.GradScaler() if config.amp else None
    
    # Create early stopping
    early_stopping = EarlyStopping(patience=50, min_delta=1e-4)
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler)
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f"Resuming from epoch {start_epoch}")
    
    # Training loop
    logger.info("Starting training...")
    best_dice = 0.0
    
    for epoch in range(start_epoch, config.num_epochs):
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, criterion, 
            device, epoch, logger, scaler
        )
        
        # Validate
        if epoch % config.val_interval == 0:
            val_metrics = validate_epoch(
                model, val_loader, criterion, device, epoch, logger
            )
            
            # Save best model
            if val_metrics['dice'] > best_dice:
                best_dice = val_metrics['dice']
                save_checkpoint(
                    model, optimizer, scheduler, epoch, val_metrics,
                    os.path.join(config.model_dir, f"best_model_fold{args.fold}.pth")
                )
                logger.info(f"New best model saved with Dice: {best_dice:.4f}")
            
            # Early stopping
            if early_stopping(val_metrics['dice']):
                logger.info("Early stopping triggered")
                break
        
        # Save checkpoint periodically
        if epoch % config.save_interval == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, train_metrics,
                os.path.join(config.model_dir, f"checkpoint_fold{args.fold}_epoch{epoch}.pth")
            )
        
        # Update scheduler
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics['loss'])
            else:
                scheduler.step()
        
        # Clear cache
        if config.empty_cache:
            torch.cuda.empty_cache()
    
    logger.info("Training completed!")
    logger.info(f"Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
