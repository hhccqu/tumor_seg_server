import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = (15, 10)


def load_nifti(path: Path):
    img = nib.load(str(path))
    return img.get_fdata(), img.affine


def show_slices(slices, titles, cmap_list, suptitle):
    fig, axes = plt.subplots(3, len(slices), figsize=(5 * len(slices), 12))
    for i, (slc_group, cmaps) in enumerate(zip(slices, cmap_list)):
        for j, (slc, cmap) in enumerate(zip(slc_group, cmaps)):
            ax = axes[j, i] if len(slices) > 1 else axes[j]
            ax.imshow(np.rot90(slc), cmap=cmap, interpolation="nearest")
            ax.axis("off")
            if j == 0:
                ax.set_title(titles[i], fontsize=14)
    plt.suptitle(suptitle, fontsize=18)
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser("Visualize CT, prior map and label in three planes")
    parser.add_argument("--case_id", required=True, help="Patient ID, e.g. CHUM-001")
    parser.add_argument("--dataset_dir", required=True, type=Path,
                        help="Path to DatasetXXX in nnUNet_raw (contains imagesTr & labelsTr)")
    parser.add_argument("--save", action="store_true", help="Save png instead of show")
    args = parser.parse_args()

    images_tr = args.dataset_dir / "imagesTr"
    labels_tr = args.dataset_dir / "labelsTr"

    ct_path = images_tr / f"{args.case_id}_0000.nii.gz"
    prior_path = images_tr / f"{args.case_id}_0001.nii.gz"
    label_path = labels_tr / f"{args.case_id}.nii.gz"

    if not ct_path.exists():
        raise FileNotFoundError(ct_path)
    if not prior_path.exists():
        raise FileNotFoundError(prior_path)
    if not label_path.exists():
        raise FileNotFoundError(label_path)

    ct, _ = load_nifti(ct_path)
    prior, _ = load_nifti(prior_path)
    lab, _ = load_nifti(label_path)

    # Normalize CT for display
    ct_disp = np.clip((ct + 1000) / 1500, 0, 1)

    mid_axial = ct.shape[2] // 2
    mid_cor = ct.shape[1] // 2
    mid_sag = ct.shape[0] // 2

    slices_ct = [
        [ct_disp[:, :, mid_axial], ct_disp[:, mid_cor, :], ct_disp[mid_sag, :, :]]
    ]
    slices_prior = [
        [prior[:, :, mid_axial], prior[:, mid_cor, :], prior[mid_sag, :, :]]
    ]
    slices_lab = [
        [lab[:, :, mid_axial], lab[:, mid_cor, :], lab[mid_sag, :, :]]
    ]

    slices_all = list(zip(slices_ct[0], slices_prior[0], slices_lab[0]))
    # reorganize to per plane lists
    axial = [slices_ct[0][0], slices_prior[0][0], slices_lab[0][0]]
    cor = [slices_ct[0][1], slices_prior[0][1], slices_lab[0][1]]
    sag = [slices_ct[0][2], slices_prior[0][2], slices_lab[0][2]]

    slices_to_show = [axial, cor, sag]
    titles = ["Axial", "Coronal", "Sagittal"]
    cmaps = [["gray", "hot", "jet"]] * 3

    if args.save:
        matplotlib.use("Agg")
    show_slices(slices_to_show, titles,
                cmap_list=cmaps,
                suptitle=f"{args.case_id} CT | Prior | Label")

    if args.save:
        out_png = args.dataset_dir / f"{args.case_id}_viz.png"
        plt.savefig(out_png)
        print(f"Saved to {out_png}")


if __name__ == "__main__":
    main() 