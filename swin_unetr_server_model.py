"""
Model definition for Swin UNETR GTVp/GTVn segmentation - Server Version
服务器版本的Swin UNETR模型定义
"""

import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR
from monai.networks.layers import Norm
import torchinfo
from typing import Dict


def create_model(config) -> nn.Module:
    """
    Create Swin UNETR model
    
    Args:
        config: Configuration object
        
    Returns:
        Swin UNETR model
    """
    model = SwinUNETR(
        img_size=config.img_size,
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        depths=config.depths,
        num_heads=config.num_heads,
        feature_size=config.feature_size,
        norm_name=config.norm_name,
        drop_rate=config.drop_rate,
        attn_drop_rate=config.attn_drop_rate,
        dropout_path_rate=config.dropout_path_rate,
        normalize=config.normalize,
        use_checkpoint=config.use_checkpoint,
        spatial_dims=config.spatial_dims,
    )
    
    # Load pretrained weights if specified
    if config.pretrained and config.pretrained_path:
        print(f"Loading pretrained weights from {config.pretrained_path}")
        checkpoint = torch.load(config.pretrained_path, map_location='cpu')
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    
    return model


def print_model_info(model: nn.Module, config) -> None:
    """
    Print model information
    
    Args:
        model: Model to print info for
        config: Configuration object
    """
    print("=" * 50)
    print("Swin UNETR Model Information")
    print("=" * 50)
    
    # Basic model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: Swin UNETR")
    print(f"Input size: {config.img_size}")
    print(f"Input channels: {config.in_channels}")
    print(f"Output channels: {config.out_channels}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Model architecture details
    print(f"\nArchitecture Details:")
    print(f"  Depths: {config.depths}")
    print(f"  Number of heads: {config.num_heads}")
    print(f"  Feature size: {config.feature_size}")
    print(f"  Normalization: {config.norm_name}")
    print(f"  Dropout rate: {config.drop_rate}")
    print(f"  Attention dropout rate: {config.attn_drop_rate}")
    print(f"  Dropout path rate: {config.dropout_path_rate}")
    print(f"  Use checkpoint: {config.use_checkpoint}")
    print(f"  Spatial dimensions: {config.spatial_dims}")
    
    # Memory usage estimation
    try:
        # Create a dummy input to estimate memory usage
        dummy_input = torch.randn(1, config.in_channels, *config.img_size)
        if torch.cuda.is_available():
            dummy_input = dummy_input.cuda()
            model = model.cuda()
        
        # Estimate memory usage
        with torch.no_grad():
            output = model(dummy_input)
        
        input_size = dummy_input.element_size() * dummy_input.nelement()
        output_size = output.element_size() * output.nelement()
        
        print(f"\nMemory Usage Estimation:")
        print(f"  Input size: {input_size / 1024**2:.2f} MB")
        print(f"  Output size: {output_size / 1024**2:.2f} MB")
        
        # Model summary using torchinfo
        try:
            print(f"\nModel Summary:")
            summary = torchinfo.summary(
                model, 
                input_size=(1, config.in_channels, *config.img_size),
                verbose=0,
                col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds"],
                depth=3
            )
            print(summary)
        except Exception as e:
            print(f"Could not generate detailed summary: {e}")
            
    except Exception as e:
        print(f"Could not estimate memory usage: {e}")
    
    print("=" * 50)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters
    
    Args:
        model: Model to count parameters for
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params
    }


def get_model_size_mb(model: nn.Module) -> float:
    """
    Get model size in MB
    
    Args:
        model: Model to get size for
        
    Returns:
        Model size in MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024**2
    return size_mb
