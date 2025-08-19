#!/usr/bin/env python3
"""visualize_roi_results_multi.py
-----------------------------------
Visualize ROI resampled results with explicit GTVp/GTVn color coding.
Supports multi-label visualization with different colors for each label type.

Usage:
python visualize_roi_results_multi.py \
  --ct_dir /path/to/ct \
  --label_dir /path/to/label \
  --output_dir /path/to/vis

Outputs:
  <output_dir>/{PID}_axial.png
  <output_dir>/{PID}_sagittal.png  
  <output_dir>/{PID}_coronal.png
  <output_dir>/{PID}_summary.png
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
    p = argparse.ArgumentParser("Visualize ROI results with GTVp/GTVn distinction")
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
    p.add_argument('--alpha', type=float, default=0.6,
                   help='Label overlay transparency (0-1)')
    return p.parse_args()


def find_max_area_slice(label_array, axis=0):
    """Find slice with maximum total label area along given axis."""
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


def create_single_view_multi(ct_array, label_array, slice_idx, axis, window_center, window_width, alpha=0.6):
    """Create visualization for single view with GTVp/GTVn distinction."""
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    
    # CT only
    ax1.imshow(ct_windowed, cmap='gray', interpolation='nearest')
    ax1.set_title(f'CT - {title}')
    ax1.axis('off')
    
    # CT + Labels overlay
    ax2.imshow(ct_windowed, cmap='gray', interpolation='nearest')
    
    # Check for different label types
    unique_labels = np.unique(label_slice)
    has_gtvp = 1 in unique_labels
    has_gtvn = 2 in unique_labels
    
    # Overlay GTVp (label=1) in red
    if has_gtvp:
        gtvp_mask = label_slice == 1
        if np.any(gtvp_mask):
            ax2.imshow(np.ma.masked_where(~gtvp_mask, label_slice), 
                      cmap='Reds', alpha=alpha, interpolation='nearest')
    
    # Overlay GTVn (label=2) in blue
    if has_gtvn:
        gtvn_mask = label_slice == 2
        if np.any(gtvn_mask):
            ax2.imshow(np.ma.masked_where(~gtvn_mask, label_slice), 
                      cmap='Blues', alpha=alpha, interpolation='nearest')
    
    # Create legend
    legend_elements = []
    if has_gtvp:
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor='red', alpha=alpha, label='GTVp'))
    if has_gtvn:
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor='blue', alpha=alpha, label='GTVn'))
    
    if legend_elements:
        ax2.legend(handles=legend_elements, loc='upper right')
    
    ax2.set_title(f'CT + Labels - {title}')
    ax2.axis('off')
    
    plt.tight_layout()
    return fig


def create_summary_view_multi(ct_array, label_array, slice_indices, window_center, window_width, alpha=0.6):
    """Create 3x2 summary view with GTVp/GTVn distinction."""
    fig, axes = plt.subplots(3, 2, figsize=(15, 20))
    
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
        
        # CT + Labels overlay
        axes[row, 1].imshow(ct_windowed, cmap='gray', interpolation='nearest')
        
        # Check for different label types
        unique_labels = np.unique(label_slice)
        has_gtvp = 1 in unique_labels
        has_gtvn = 2 in unique_labels
        
        # Overlay GTVp (label=1) in red
        if has_gtvp:
            gtvp_mask = label_slice == 1
            if np.any(gtvp_mask):
                axes[row, 1].imshow(np.ma.masked_where(~gtvp_mask, label_slice), 
                                  cmap='Reds', alpha=alpha, interpolation='nearest')
        
        # Overlay GTVn (label=2) in blue
        if has_gtvn:
            gtvn_mask = label_slice == 2
            if np.any(gtvn_mask):
                axes[row, 1].imshow(np.ma.masked_where(~gtvn_mask, label_slice), 
                                  cmap='Blues', alpha=alpha, interpolation='nearest')
        
        # Create legend
        legend_elements = []
        if has_gtvp:
            legend_elements.append(plt.Rectangle((0,0),1,1, facecolor='red', alpha=alpha, label='GTVp'))
        if has_gtvn:
            legend_elements.append(plt.Rectangle((0,0),1,1, facecolor='blue', alpha=alpha, label='GTVn'))
        
        if legend_elements:
            axes[row, 1].legend(handles=legend_elements, loc='upper right')
        
        axes[row, 1].set_title(f'CT + Labels - {view_name} (slice {slice_idx})')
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
        
        # Check label types
        unique_labels = np.unique(label_array)
        print(f'{pid}: Found labels {unique_labels}')
        
        # Find max area slices for each view
        max_slices = []
        for axis in [0, 1, 2]:  # axial, sagittal, coronal
            max_slice = find_max_area_slice(label_array, axis)
            max_slices.append(max_slice)
        
        # Create individual views
        view_names = ['axial', 'sagittal', 'coronal']
        for axis, view_name, slice_idx in zip([0, 1, 2], view_names, max_slices):
            fig = create_single_view_multi(
                ct_array, label_array, slice_idx, axis,
                args.window_level[0], args.window_level[1], args.alpha
            )
            out_path = args.output_dir / f'{pid}_{view_name}.png'
            fig.savefig(out_path, dpi=args.dpi, bbox_inches='tight')
            plt.close(fig)
        
        # Create summary view
        fig = create_summary_view_multi(
            ct_array, label_array, max_slices,
            args.window_level[0], args.window_level[1], args.alpha
        )
        summary_path = args.output_dir / f'{pid}_summary.png'
        fig.savefig(summary_path, dpi=args.dpi, bbox_inches='tight')
        plt.close(fig)
    
    print(f'Visualization completed. Results saved to {args.output_dir}')


if __name__ == '__main__':
    main() 