# NNUNet Training Pipeline for HECKTOR 2025 GTVp/GTVn

This folder contains utility scripts to prepare the HECKTOR 2025 dataset and run a full **nnUNet v2** training pipeline on the server.

## Directory layout
```
/public/home/lingshan/HECKTOR2025
 └── NNUNET_729
     ├── prepare_dataset.py     ← organize data & create dataset.json
     ├── train_nnUNet.sh        ← preprocessing ▶ training ▶ evaluation
     └── nnUNet_*               ← automatically created by nnUNet
```

## 1. Gather raw data
Place the resampled & cropped volumes in the following directories (already done):

```
/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/
 ├── ct    ← CT images (*.nii or *.nii.gz)
 └── label ← Corresponding labels (same filename as CT)
```

## 2. Prepare nnUNet task directory
```
module load cuda/11.7  # or activate your CUDA env (if on HPC)
conda activate nnunet  # activate env where nnUNet v2 is installed

python prepare_dataset.py \
    --ct_dir   /public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/ct \
    --label_dir /public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/label \
    --task_id   729 \
    --task_name HECKTOR_GTVpGTVn \
    --raw_data_base /public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw \
    --use_symlink   # optional: save disk space
```
This will create `Task729_HECKTOR_GTVpGTVn/` under `nnUNet_raw` with the correct **imagesTr**/**labelsTr** structure and a `dataset.json`.

## 3. Run preprocessing & training
```
bash train_nnUNet.sh 0   # 0 = GPU ID
```
The script automatically sets the required environment variables, runs planning & preprocessing, trains all five folds, predicts validation sets, and evaluates results. Adjust the script if you only need a subset of folds or wish to train with multiple GPUs.

### Notes
* The script assumes **nnUNet v2** CLI tools are in `PATH`. If you still use nnUNet v1, adapt the commands accordingly (`nnUNet_plan_and_preprocess` / `nnUNet_train`).
* To resume training or run inference on test cases, consult the official nnUNet documentation.

---
Maintainer: lingshan 