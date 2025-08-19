# Experiment 84 – Prepare ROI-resampled GTVp80 dataset for nnUNet

This folder contains utility files to convert the **roi_resampled_gtvp80** dataset into the **nnUNet raw** directory structure.

## Files

* `prepare_nnunet_gtvp80.py` – Python script that performs the actual conversion.
* `prepare_nnunet_gtvp80_slurm.sh` – Example SLURM batch script that launches the conversion on the cluster.

## Quick start (local)

```bash
# Activate your nnUNet environment first
conda activate nnunet

python experiment_84/prepare_nnunet_gtvp80.py \
    --ct_dir /public/home/lingshan/HECKTOR2025/roi_resampled_gtvp80/ct \
    --label_dir /public/home/lingshan/HECKTOR2025/roi_resampled_gtvp80/label \
    --task_id 840 \
    --task_name HECKTOR_GTVp80 \
    --raw_data_base /public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw \
    --use_symlink
```

This will create `nnUNet_raw/Dataset840_HECKTOR_GTVp80/` with the usual sub-folders **imagesTr**, **labelsTr**, and **dataset.json**.

## Submit as a SLURM job

Adjust paths in `prepare_nnunet_gtvp80_slurm.sh` if necessary and submit:

```bash
sbatch experiment_84/prepare_nnunet_gtvp80_slurm.sh
```

## Notes

* The script searches for CT files matching `*__CT.nii.gz` and expects corresponding label masks named `PID__gtv.nii.gz` in the *label* directory.
* By default the images are **symlinked** into the nnUNet directory to save disk space. Remove the `--use_symlink` flag (or comment it in the SLURM script) if you prefer physical copies.
* Only training data are handled; test set creation would follow the same principle but is not included here. 