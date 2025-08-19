#!/usr/bin/env python3
"""visualize_roi_results.py
-----------------------------------
Visualize ROI resampled results in three orthogonal planes (axial, sagittal, coronal)
at the slice with maximum GTVp area for each case.

Usage:
python visualize_roi_results.py \
  --ct_dir /path/to/ct \
  --label_dir /path/to/label \
  --output_dir /path/to/vis \
  --window_level 40 400  # CT window/level

Outputs:
  <output_dir>/{PID}_axial.png
  <output_dir>/{PID}_sagittal.png  
  <output_dir>/{PID}_coronal.png
  <output_dir>/{PID}_summary.png  # 3x2 grid with all views
"""
import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')


def parse_args():
    p = argparse.ArgumentParser("Visualize ROI results in 3 orthogonal planes")
    p.add_argument('--ct_dir', type=Path, required=True,
                   help='Directory with CT volumes (PID__CT.nii.gz)')
    p.add_argument('--label_dir', type=Path, required=True,
                   help='Directory with label volumes (PID__gtv.nii.gz)')
    p.add_argument('--output_dir', type=Path, required=True,
                   help='Output directory for visualizations')
    p.add_argument('--window_level', type=float, nargs=2, default=[40, 400],
                   help='CT window/level for display')
    p.add_argument('--dpi', type=int, default=150,
                   help='Output image DPI')
    p.add_argument('--label_color', type=str, default='Reds',
                   help='Label color (Reds, Blues, Greens, hot, jet, etc.)')
    p.add_argument('--alpha', type=float, default=0.6,
                   help='Label overlay transparency (0-1)')
    return p.parse_args()


def find_max_area_slice(label_array, axis=0):
    """Find slice with maximum GTVp area along given axis."""
    if axis == 0:  # axial (z-axis)
        areas = np.sum(label_array > 0, axis=(1, 2))
    elif axis == 1:  # sagittal (x-axis) 
        areas = np.sum(label_array > 0, axis=(0, 2))
    else:  # coronal (y-axis)
        areas = np.sum(label_array > 0, axis=(0, 1))
    
    if np.max(areas) == 0:
        return label_array.shape[axis] // 2  # fallback to center slice
    
    return np.argmax(areas)


def apply_ct_window(ct_array, window_center, window_width):
    """Apply CT window/level for better visualization."""
    min_val = window_center - window_width // 2
    max_val = window_center + window_width // 2
    ct_windowed = np.clip(ct_array, min_val, max_val)
    ct_normalized = (ct_windowed - min_val) / (max_val - min_val)
    return ct_normalized


def create_single_view(ct_array, label_array, slice_idx, axis, window_center, window_width, 
                      label_color='Reds', alpha=0.6):
    """Create visualization for single view."""
    # Extract slice
    if axis == 0:  # axial
        ct_slice = ct_array[slice_idx, :, :]
        label_slice = label_array[slice_idx, :, :]
        title = f'Axial (z={slice_idx})'
    elif axis == 1:  # sagittal
        ct_slice = ct_array[:, :, slice_idx]
        label_slice = label_array[:, :, slice_idx]
        title = f'Sagittal (x={slice_idx})'
    else:  # coronal
        ct_slice = ct_array[:, slice_idx, :]
        label_slice = label_array[:, slice_idx, :]
        title = f'Coronal (y={slice_idx})'
    
    # Apply CT window
    ct_windowed = apply_ct_window(ct_slice, window_center, window_width)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    
    # CT only
    ax1.imshow(ct_windowed, cmap='gray', interpolation='nearest')
    ax1.set_title(f'CT - {title}')
    ax1.axis('off')
    
    # CT + Label overlay
    ax2.imshow(ct_windowed, cmap='gray', interpolation='nearest')
    mask = label_slice > 0
    if np.any(mask):
        ax2.imshow(np.ma.masked_where(~mask, label_slice), 
                  cmap=label_color, alpha=alpha, interpolation='nearest')
    ax2.set_title(f'CT + GTVp - {title}')
    ax2.axis('off')
    
    plt.tight_layout()
    return fig


def create_summary_view(ct_array, label_array, slice_indices, window_center, window_width,
                       label_color='Reds', alpha=0.6):
    """Create 3x2 summary view with all three planes."""
    fig, axes = plt.subplots(3, 2, figsize=(12, 18))
    
    views = [
        (0, 'Axial', slice_indices[0]),
        (1, 'Sagittal', slice_indices[1]), 
        (2, 'Coronal', slice_indices[2])
    ]
    
    for row, (axis, view_name, slice_idx) in enumerate(views):
        # Extract slice
        if axis == 0:  # axial
            ct_slice = ct_array[slice_idx, :, :]
            label_slice = label_array[slice_idx, :, :]
        elif axis == 1:  # sagittal
            ct_slice = ct_array[:, :, slice_idx]
            label_slice = label_array[:, :, slice_idx]
        else:  # coronal
            ct_slice = ct_array[:, slice_idx, :]
            label_slice = label_array[:, slice_idx, :]
        
        # Apply CT window
        ct_windowed = apply_ct_window(ct_slice, window_center, window_width)
        
        # CT only
        axes[row, 0].imshow(ct_windowed, cmap='gray', interpolation='nearest')
        axes[row, 0].set_title(f'CT - {view_name} (slice {slice_idx})')
        axes[row, 0].axis('off')
        
        # CT + Label overlay
        axes[row, 1].imshow(ct_windowed, cmap='gray', interpolation='nearest')
        mask = label_slice > 0
        if np.any(mask):
            axes[row, 1].imshow(np.ma.masked_where(~mask, label_slice),
                              cmap=label_color, alpha=alpha, interpolation='nearest')
        axes[row, 1].set_title(f'CT + GTVp - {view_name} (slice {slice_idx})')
        axes[row, 1].axis('off')
    
    plt.tight_layout()
    return fig


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    ct_paths = sorted(list(args.ct_dir.glob('*__CT.nii.gz')))
    
    for ct_path in tqdm(ct_paths, desc='Visualizing'):
        pid = ct_path.stem.split('__')[0]
        label_path = args.label_dir / f'{pid}__gtv.nii.gz'
        
        if not label_path.exists():
            print(f'[skip] label not found for {pid}')
            continue
        
        # Load images
        ct_img = sitk.ReadImage(str(ct_path))
        label_img = sitk.ReadImage(str(label_path))
        
        ct_array = sitk.GetArrayFromImage(ct_img)
        label_array = sitk.GetArrayFromImage(label_img)
        
        # Find max area slices for each view
        max_slices = []
        for axis in [0, 1, 2]:  # axial, sagittal, coronal
            max_slice = find_max_area_slice(label_array, axis)
            max_slices.append(max_slice)
        
        # Create individual views
        view_names = ['axial', 'sagittal', 'coronal']
        for axis, view_name, slice_idx in zip([0, 1, 2], view_names, max_slices):
            fig = create_single_view(
                ct_array, label_array, slice_idx, axis,
                args.window_level[0], args.window_level[1],
                args.label_color, args.alpha
            )
            out_path = args.output_dir / f'{pid}_{view_name}.png'
            fig.savefig(out_path, dpi=args.dpi, bbox_inches='tight')
            plt.close(fig)
        
        # Create summary view
        fig = create_summary_view(
            ct_array, label_array, max_slices,
            args.window_level[0], args.window_level[1],
            args.label_color, args.alpha
        )
        summary_path = args.output_dir / f'{pid}_summary.png'
        fig.savefig(summary_path, dpi=args.dpi, bbox_inches='tight')
        plt.close(fig)
    
    print(f'Visualization completed. Results saved to {args.output_dir}')


if __name__ == '__main__':
    main() 