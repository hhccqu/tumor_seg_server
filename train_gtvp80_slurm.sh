#!/bin/bash
# SLURM 作业提交脚本 - nnUNet 训练 Dataset843 (GTVp, axis25)

###################### SLURM RESOURCES ######################
#SBATCH -p gpu_h20            # GPU 队列（根据实际情况调整）
#SBATCH -N 1                  # 1 个节点
#SBATCH --gres=gpu:1          # 1 张 GPU
#SBATCH --cpus-per-task=8     # 8 CPU 线程
#SBATCH --mem=32G             # 32 GB 系统内存
#SBATCH -J nnUNet843_train    # 作业名称
#SBATCH -t 72:00:00           # 最长 72 小时
#SBATCH -o %x.o%j            # 标准输出日志
#SBATCH -e %x.e%j            # 错误日志
############################################################

###################### 路径设置 ########################
export nnUNet_raw="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"
export nnUNet_preprocessed="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_preprocessed"
export nnUNet_results="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results"
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
############################################################

mkdir -p "$CODE_DIR/logs" "$nnUNet_results"

###################### 加载环境 ########################
module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

###################### 日志捕获 ########################
LOG_FILE="$CODE_DIR/logs/train_843_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== nnUNet 训练 Dataset843 (GTVp, axis25) ====="
echo "作业 ID: $SLURM_JOB_ID | 节点: $(hostname)"
echo "开始时间: $(date)"
echo "GPU: $CUDA_VISIBLE_DEVICES"

cd "$CODE_DIR" || exit 1

###################### 5-fold 训练 ######################
for FOLD in 0 1 2 3 4; do
  echo "\n=== 开始训练 Fold ${FOLD} ==="
  nnUNetv2_train 843 3d_fullres ${FOLD}
  STATUS=$?
  if [ $STATUS -ne 0 ]; then
    echo "Fold ${FOLD} 训练失败 (ExitCode=$STATUS)"; continue; fi

  echo "Fold ${FOLD} 训练完成，准备验证集子集..."
  PRED_DIR="$nnUNet_results/Dataset843_HECKTOR_GTVp_axis25/fold_${FOLD}_val"
  IMG_ALL="$nnUNet_raw/Dataset843_HECKTOR_GTVp_axis25/imagesTr"
  LBL_ALL="$nnUNet_raw/Dataset843_HECKTOR_GTVp_axis25/labelsTr"
  SPLIT_JSON="$nnUNet_preprocessed/Dataset843_HECKTOR_GTVp_axis25/splits_final.json"
  mkdir -p "$PRED_DIR"
  TMP_IMG="$PRED_DIR/_val_images"; TMP_LBL="$PRED_DIR/_val_labels"
  mkdir -p "$TMP_IMG" "$TMP_LBL"
  export SPLIT_JSON IMG_ALL LBL_ALL TMP_IMG TMP_LBL FOLD
  python - <<'PY'
import json, os, sys
split = os.environ['SPLIT_JSON']
img_all = os.environ['IMG_ALL']
lbl_all = os.environ['LBL_ALL']
out_i = os.environ['TMP_IMG']
out_l = os.environ['TMP_LBL']
fold = int(os.environ['FOLD'])
with open(split, 'r') as f:
    d = json.load(f)
val = d[fold]['val']
ci = cl = 0
for pid in val:
    si = os.path.join(img_all, f"{pid}_0000.nii.gz")
    di = os.path.join(out_i,  f"{pid}_0000.nii.gz")
    sl = os.path.join(lbl_all, f"{pid}.nii.gz")
    dl = os.path.join(out_l,  f"{pid}.nii.gz")
    if os.path.exists(si):
        try:
            if not os.path.exists(di): os.symlink(si, di)
            ci += 1
        except FileExistsError:
            pass
    else:
        print(f"[warn] missing image: {si}", file=sys.stderr)
    if os.path.exists(sl):
        try:
            if not os.path.exists(dl): os.symlink(sl, dl)
            cl += 1
        except FileExistsError:
            pass
    else:
        print(f"[warn] missing label: {sl}", file=sys.stderr)
print(f"Prepared {ci} images and {cl} labels for fold {fold}", file=sys.stderr)
PY

  echo "Fold ${FOLD} 验证集推理..."
  nnUNetv2_predict \
    -d 843 \
    -i "$TMP_IMG" \
    -o "$PRED_DIR" \
    -f ${FOLD} -c 3d_fullres \
    -chk checkpoint_best.pth \
    --save_probabilities

  echo "计算验证集 Dice (label=1)..."
  nnUNetv2_evaluate_simple "$TMP_LBL" "$PRED_DIR" -l 1 -o "$PRED_DIR/summary.json"
  if command -v jq >/dev/null 2>&1; then
    jq -r '.per_case | to_entries[] | [.key, .value] | @csv' \
      "$PRED_DIR/summary.json" > "$PRED_DIR/summary.csv" && echo "已保存 $PRED_DIR/summary.csv"
  fi

done

###################### 集成（仅聚合已完成折） ########################
echo "\n=== 集成各 Fold 结果 ==="
ENSEMBLE_OUT="$nnUNet_results/Dataset843_HECKTOR_GTVp_axis25/ensemble_val"

INPUT_DIRS=""
for F in 0 1 2 3 4; do
  D="$nnUNet_results/Dataset843_HECKTOR_GTVp_axis25/fold_${F}_val"
  if [ -d "$D" ]; then INPUT_DIRS+="$D "; fi
done

if [ -n "$INPUT_DIRS" ]; then
  nnUNetv2_ensemble -i $INPUT_DIRS -o "$ENSEMBLE_OUT" -np 8
  nnUNetv2_evaluate_simple \
    "$nnUNet_raw/Dataset843_HECKTOR_GTVp_axis25/labelsTr" \
    "$ENSEMBLE_OUT" -l 1
else
  echo "没有可用的折结果用于集成，跳过。"
fi

echo "\n全部完成！"
echo "结束时间: $(date)" 