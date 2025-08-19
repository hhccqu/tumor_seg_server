#!/usr/bin/env python3
"""
visualize_cv_comparison.py
-----------------------------------
Overlay CT with two sets of predictions (A & B) and save comparison figures.

Typical usage:
  python visualize_cv_comparison.py \
    --ct_dir /path/to/nnUNet_raw/Dataset842_.../imagesTr \
    --pred_a /path/to/nnUNet_results/.../cv_val \
    --pred_b /path/to/nnUNet_results/.../cv_val_pp \
    --out_dir /path/to/output_dir \
    --window_level 40 400 --dpi 150 --alpha 0.5

Output (per case PID):
  out_dir/PID_compare.png  # 3-axis: CT, CT+predA, CT+predB, plus axial diff inset
"""
import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser("Overlay CT with two prediction sets and compare (axial-only 4-panel) and export stats")
    p.add_argument('--ct_dir', type=Path, required=True,
                   help='Directory of CT volumes (PID_0000.nii.gz)')
    p.add_argument('--pred_a', type=Path, required=True,
                   help='Directory of predictions set A (PID.nii.gz)')
    p.add_argument('--pred_b', type=Path, required=True,
                   help='Directory of predictions set B (PID.nii.gz)')
    p.add_argument('--label_dir', type=Path, required=True,
                   help='Directory of ground-truth labels (PID.nii.gz)')
    p.add_argument('--out_dir', type=Path, required=True,
                   help='Output directory for figures')
    p.add_argument('--window_level', type=float, nargs=2, default=[40.0, 400.0],
                   help='CT display window center and width (HU)')
    p.add_argument('--dpi', type=int, default=150, help='Figure DPI')
    p.add_argument('--alpha', type=float, default=0.5, help='Overlay alpha')
    p.add_argument('--stats_csv', type=Path, default=None, help='CSV path for per-case statistics (default: out_dir/statistics.csv)')
    return p.parse_args()


def hu_window(img: np.ndarray, center: float, width: float) -> np.ndarray:
    lo = center - width / 2.0
    hi = center + width / 2.0
    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo + 1e-8)
    return img


def load_case(ct_dir: Path, pred_dir: Path, pid: str):
    ct_path = ct_dir / f"{pid}_0000.nii.gz"
    pr_path = pred_dir / f"{pid}.nii.gz"
    if not ct_path.exists() or not pr_path.exists():
        return None, None
    ct_sitk = sitk.ReadImage(str(ct_path))
    pr_sitk = sitk.ReadImage(str(pr_path))
    return ct_sitk, pr_sitk


def to_numpy(img_sitk: sitk.Image) -> np.ndarray:
    # SimpleITK array is z,y,x
    return sitk.GetArrayFromImage(img_sitk)


def choose_axial_index(gt: np.ndarray) -> int:
    # Prefer slice with max GT area; fallback to mid
    if gt.ndim == 3 and gt.size > 0:
        per_slice = (gt > 0).sum(axis=(1, 2))
        if per_slice.max() > 0:
            return int(per_slice.argmax())
    return gt.shape[0] // 2


def make_compare_figure(pid: str,
                        ct_arr: np.ndarray,
                        gt: np.ndarray,
                        pa: np.ndarray,
                        pb: np.ndarray,
                        wl_center: float,
                        wl_width: float,
                        alpha: float,
                        dpi: int,
                        out_path: Path):
    z_mid = choose_axial_index(gt)
    y_mid = ct_arr.shape[1] // 2
    x_mid = ct_arr.shape[2] // 2

    ct_ax = hu_window(ct_arr[z_mid].astype(np.float32), wl_center, wl_width)
    # axial only layout requested
    gt_ax = (gt[z_mid] > 0).astype(np.uint8)

    pa_ax = (pa[z_mid] > 0).astype(np.uint8)
    pb_ax = (pb[z_mid] > 0).astype(np.uint8)
    
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])

    # Panel 1: CT + GT (axial)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(ct_ax, cmap='gray')
    ax1.set_title(f'{pid} - CT (axial)')
    ax1.axis('off')

    # Panel 2: CT + GT (axial)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(ct_ax, cmap='gray')
    ax2.imshow(np.ma.masked_where(gt_ax == 0, gt_ax), cmap='spring', alpha=alpha)
    ax2.set_title('CT + GT')
    ax2.axis('off')

    # Panel 3: CT + GT + A (axial)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(ct_ax, cmap='gray')
    ax3.imshow(np.ma.masked_where(gt_ax == 0, gt_ax), cmap='spring', alpha=alpha)
    ax3.imshow(np.ma.masked_where(pa_ax == 0, pa_ax), cmap='autumn', alpha=alpha)
    ax3.set_title('CT + GT + A')
    ax3.axis('off')

    # Panel 4: CT + GT + B and CT + A + B overlay
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.imshow(ct_ax, cmap='gray')
    # show A+B without GT first for differentiation
    ax4.imshow(np.ma.masked_where(pa_ax == 0, pa_ax), cmap='autumn', alpha=alpha*0.8)
    ax4.imshow(np.ma.masked_where(pb_ax == 0, pb_ax), cmap='winter', alpha=alpha*0.8)
    ax4.set_title('CT + A + B')
    ax4.axis('off')

    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # gather PIDs from pred_a
    pred_files = sorted([p for p in args.pred_a.glob('*.nii.gz') if p.is_file()])
    if not pred_files:
        print(f"No prediction files found in {args.pred_a}")
        return

    stats = []
    for p in pred_files:
        name = p.name
        pid = name[:-7] if name.endswith('.nii.gz') else p.stem
        ct_sitk, pa_sitk = load_case(args.ct_dir, args.pred_a, pid)
        if ct_sitk is None:
            print(f"[skip] missing CT or pred A for {pid}")
            continue
        _, pb_sitk = load_case(args.ct_dir, args.pred_b, pid)
        if pb_sitk is None:
            print(f"[skip] missing pred B for {pid}")
            continue
        # load GT
        _, gt_sitk = load_case(args.ct_dir, args.label_dir, pid)
        if gt_sitk is None:
            print(f"[skip] missing GT for {pid}")
            continue

        ct_arr = to_numpy(ct_sitk).astype(np.float32)
        gt_arr = to_numpy(gt_sitk).astype(np.uint8)
        pa_arr = to_numpy(pa_sitk).astype(np.uint8)
        pb_arr = to_numpy(pb_sitk).astype(np.uint8)

        # stats (counts & volumes only, no Dice/IoU)
        a = (pa_arr > 0)
        b = (pb_arr > 0)
        g = (gt_arr > 0)
        voxel_vol = np.prod(ct_sitk.GetSpacing())  # mm^3
        def count(x):
            n = int(x.sum())
            v_ml = n * voxel_vol / 1000.0
            return n, v_ml
        n_gt, v_gt = count(g)
        n_a, v_a = count(a)
        n_b, v_b = count(b)
        a_only = a & (~b)
        b_only = b & (~a)
        symdiff = a ^ b
        n_a_only, v_a_only = count(a_only)
        n_b_only, v_b_only = count(b_only)
        n_symdiff, v_symdiff = count(symdiff)
        union_ab = (a | b).sum()
        pct_a_only = (n_a_only / (union_ab + 1e-8)) * 100.0
        pct_b_only = (n_b_only / (union_ab + 1e-8)) * 100.0
        stats.append({
            'pid': pid,
            'vox_gt': n_gt, 'ml_gt': v_gt,
            'vox_a': n_a, 'ml_a': v_a,
            'vox_b': n_b, 'ml_b': v_b,
            'vox_a_only': n_a_only, 'ml_a_only': v_a_only,
            'vox_b_only': n_b_only, 'ml_b_only': v_b_only,
            'vox_symdiff': n_symdiff, 'ml_symdiff': v_symdiff,
            'pct_a_only_of_union': pct_a_only,
            'pct_b_only_of_union': pct_b_only,
        })

        out_png = args.out_dir / f"{pid}_compare.png"
        make_compare_figure(pid, ct_arr, gt_arr, pa_arr, pb_arr,
                            wl_center=args.window_level[0],
                            wl_width=args.window_level[1],
                            alpha=args.alpha,
                            dpi=args.dpi,
                            out_path=out_png)
        print(f"Saved {out_png}")

    # write stats csv
    import csv
    stats_csv = args.stats_csv if args.stats_csv is not None else (args.out_dir / 'statistics.csv')
    with open(stats_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0].keys()) if stats else ['pid'])
        writer.writeheader()
        for row in stats:
            writer.writerow(row)
    print(f"Saved stats: {stats_csv}")


if __name__ == '__main__':
    main()


