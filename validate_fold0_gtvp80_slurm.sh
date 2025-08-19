#!/bin/bash
# SLURM 作业提交脚本 - 仅验证 Dataset843 Fold 0 (GTVp, axis25)

###################### SLURM RESOURCES ######################
#SBATCH -p gpu_h20            # GPU 队列，根据实际情况修改
#SBATCH -N 1                  # 1 个节点
#SBATCH --gres=gpu:1          # 1 张 GPU
#SBATCH --cpus-per-task=4     # CPU 线程
#SBATCH --mem=16G             # 内存
#SBATCH -J val843_f0          # 作业名称
#SBATCH -t 08:00:00           # 预计 8 小时
#SBATCH -o %x.o%j            # stdout
#SBATCH -e %x.e%j            # stderr
############################################################

###################### 路径设置 ########################
export nnUNet_raw="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"
export nnUNet_results="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results"
export nnUNet_preprocessed="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_preprocessed"
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
############################################################

PRED_DIR="$nnUNet_results/Dataset843_HECKTOR_GTVp_axis25/fold_0_val"
LABEL_DIR_ALL="$nnUNet_raw/Dataset843_HECKTOR_GTVp_axis25/labelsTr"
IMAGE_DIR_ALL="$nnUNet_raw/Dataset843_HECKTOR_GTVp_axis25/imagesTr"
SPLIT_JSON="$nnUNet_preprocessed/Dataset843_HECKTOR_GTVp_axis25/splits_final.json"

module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

cd "$CODE_DIR" || exit 1

mkdir -p "$PRED_DIR"

# 仅对 Fold 0 的验证集进行评估，避免把训练样本也算进去
TMP_VAL_IMG_DIR="$PRED_DIR/_val_images"
TMP_VAL_LBL_DIR="$PRED_DIR/_val_labels"
mkdir -p "$TMP_VAL_IMG_DIR" "$TMP_VAL_LBL_DIR"

export SPLIT_JSON IMAGE_DIR_ALL LABEL_DIR_ALL TMP_VAL_IMG_DIR TMP_VAL_LBL_DIR
python - <<'PY'
import json, os, sys
split_json = os.environ['SPLIT_JSON']
images_tr = os.environ['IMAGE_DIR_ALL']
labels_tr = os.environ['LABEL_DIR_ALL']
out_img   = os.environ['TMP_VAL_IMG_DIR']
out_lbl   = os.environ['TMP_VAL_LBL_DIR']
fold = 0
with open(split_json, 'r') as f:
    d = json.load(f)
val_list = d[fold]['val']
import pathlib
created_i = 0
created_l = 0
for pid in val_list:
    src_i = os.path.join(images_tr, f"{pid}_0000.nii.gz")
    dst_i = os.path.join(out_img,  f"{pid}_0000.nii.gz")
    if os.path.exists(src_i):
        try:
            if not os.path.exists(dst_i):
                os.symlink(src_i, dst_i)
            created_i += 1
        except FileExistsError:
            pass
    else:
        print(f"[warn] missing image: {src_i}", file=sys.stderr)

    src_l = os.path.join(labels_tr, f"{pid}.nii.gz")
    dst_l = os.path.join(out_lbl,  f"{pid}.nii.gz")
    if os.path.exists(src_l):
        try:
            if not os.path.exists(dst_l):
                os.symlink(src_l, dst_l)
            created_l += 1
        except FileExistsError:
            pass
    else:
        print(f"[warn] missing label: {src_l}", file=sys.stderr)

print(f"Prepared {created_i} images and {created_l} labels for fold 0", file=sys.stderr)
PY

echo "===== Fold 0 预测 (Dataset843) ====="
nnUNetv2_predict \
  -d 843 \
  -i "$TMP_VAL_IMG_DIR" \
  -o "$PRED_DIR" \
  -f 0 -c 3d_fullres \
  -chk checkpoint_best.pth \
  --save_probabilities

if [ $? -ne 0 ]; then
  echo "预测失败."; exit 1; fi

echo "===== 评估 Dice (label 1) - Dataset843 ====="
nnUNetv2_evaluate_simple "$TMP_VAL_LBL_DIR" "$PRED_DIR" -l 1 \
  -o "$PRED_DIR/summary.json"

# 若需要 CSV 可用 jq 转换
if command -v jq >/dev/null 2>&1; then
  jq -r '.per_case | to_entries[] | [.key, .value] | @csv' \
    "$PRED_DIR/summary.json" > "$PRED_DIR/summary.csv"
  echo "已保存 summary.csv"
fi

echo "===== 完成 =====" 