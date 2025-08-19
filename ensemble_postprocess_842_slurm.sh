#!/bin/bash
# SLURM 作业提交脚本 - 对 Dataset842 执行：折内验证推理 → 集成 → 自动后处理搜索 → 后处理版折内推理 → 再集成 → 全部评估

###################### SLURM RESOURCES ######################
#SBATCH -p gpu_h20            # GPU 队列（根据实际情况调整）
#SBATCH -N 1                  # 1 个节点
#SBATCH --gres=gpu:1          # 1 张 GPU（预测用）
#SBATCH --cpus-per-task=8     # 8 CPU 线程
#SBATCH --mem=32G             # 32 GB 系统内存
#SBATCH -J nnUnet842_enspp    # 作业名称
#SBATCH -t 24:00:00           # 最长 24 小时
#SBATCH -o %x.o%j            # 标准输出日志
#SBATCH -e %x.e%j            # 错误日志
############################################################

###################### 路径设置 ########################
export nnUNet_raw="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"
export nnUNet_preprocessed="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_preprocessed"
export nnUNet_results="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results"
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
############################################################

mkdir -p "$CODE_DIR/logs"

###################### 加载环境 ########################
module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

###################### 日志捕获 ########################
LOG_FILE="$CODE_DIR/logs/ensemble_post_842_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== Dataset842 CV 验证（无泄漏）+后处理流程开始 ====="
echo "作业 ID: $SLURM_JOB_ID | 节点: $(hostname)"
echo "开始时间: $(date)"

cd "$CODE_DIR" || exit 1

DATASET=842
TASK_NAME="Dataset842_HECKTOR_GTVp_frac70"
IMAGES_TR="$nnUNet_raw/$TASK_NAME/imagesTr"
LABELS_TR="$nnUNet_raw/$TASK_NAME/labelsTr"
SPLIT_JSON="$nnUNet_preprocessed/$TASK_NAME/splits_final.json"

###################### 1) 各折独立验证推理（严格 val 子集） ######################
for F in 0 1 2 3 4; do
  # 1. 准备该fold的验证集
  OUT_DIR="$nnUNet_results/$TASK_NAME/fold_${F}_val"
  TMP_IMG="$OUT_DIR/_val_images"  # 该fold验证集图像
  TMP_LBL="$OUT_DIR/_val_labels"  # 该fold验证集标签
  mkdir -p "$OUT_DIR" "$TMP_IMG" "$TMP_LBL"
  echo "\n=== 准备并评估 Fold ${F} 验证子集 ==="
  export SPLIT_JSON IMAGES_TR LABELS_TR TMP_IMG TMP_LBL F
  python - <<'PY'
import json, os, sys
split = os.environ['SPLIT_JSON']
img_all = os.environ['IMAGES_TR']
lbl_all = os.environ['LABELS_TR']
out_i = os.environ['TMP_IMG']
out_l = os.environ['TMP_LBL']
fold = int(os.environ['F'])
with open(split, 'r') as f: d = json.load(f)
val = d[fold]['val']
ci = cl = 0
for pid in val:
    si = os.path.join(img_all, f"{pid}_0000.nii.gz")
    di = os.path.join(out_i,  f"{pid}_0000.nii.gz")
    sl = os.path.join(lbl_all, f"{pid}.nii.gz")
    dl = os.path.join(out_l,  f"{pid}.nii.gz")
    if os.path.exists(si) and not os.path.exists(di): os.symlink(si, di); ci += 1
    if os.path.exists(sl) and not os.path.exists(dl): os.symlink(sl, dl); cl += 1
print(f"Prepared {ci} images and {cl} labels for fold {fold}", file=sys.stderr)
PY

  # 若该折 val 预测不存在任何 nii，则进行推理
  if [ -z "$(ls -A "$OUT_DIR" 2>/dev/null | grep -E '^.*\.nii(\.gz)?$')" ]; then
    echo "\n=== 生成 Fold ${F} 验证预测（严格 val 子集） ==="
    nnUNetv2_predict \
      -d $DATASET \
      -i "$TMP_IMG" \
      -o "$OUT_DIR" \
      -f $F -c 3d_fullres \
      -chk checkpoint_best.pth \
      --save_probabilities
  else
    echo "Fold ${F} 验证预测已存在，跳过推理。"
  fi

  echo "评估 Fold ${F} 验证 Dice (label=1) ..."
  nnUNetv2_evaluate_simple "$TMP_LBL" "$OUT_DIR" -l 1 -o "$OUT_DIR/summary.json"
  if command -v jq >/dev/null 2>&1; then
    jq -r '.per_case | to_entries[] | [.key, .value] | @csv' \
      "$OUT_DIR/summary.json" > "$OUT_DIR/summary.csv" && echo "已保存 $OUT_DIR/summary.csv"
  fi

  # 2. 在该fold验证集上找最佳后处理
  echo "\n=== 搜索 Fold ${F} 最佳后处理 ==="
  nnUNetv2_determine_postprocessing -d $DATASET -c 3d_fullres -f $F

  # 3. 应用该fold特定的后处理参数重新预测
  OUT_DIR_PP="$nnUNet_results/$TASK_NAME/fold_${F}_val_pp"
  mkdir -p "$OUT_DIR_PP"
  echo "\n=== 生成 Fold ${F} 后处理版验证预测 ==="
  nnUNetv2_predict \
    -d $DATASET \
    -i "$TMP_IMG" \
    -o "$OUT_DIR_PP" \
    -f $F -c 3d_fullres \
    -chk checkpoint_best.pth \
    --save_probabilities

  # 4. 在该fold验证集上评估后处理效果
  echo "评估 Fold ${F} 后处理版验证 Dice (label=1) ..."
  nnUNetv2_evaluate_simple "$TMP_LBL" "$OUT_DIR_PP" -l 1 -o "$OUT_DIR_PP/summary.json"
  if command -v jq >/dev/null 2>&1; then
    jq -r '.per_case | to_entries[] | [.key, .value] | @csv' \
      "$OUT_DIR_PP/summary.json" > "$OUT_DIR_PP/summary.csv"
    echo "Fold ${F} 评估结果已保存到 $OUT_DIR_PP/summary.csv"
    # 打印平均Dice分数
    AVG_DICE=$(jq -r '.mean' "$OUT_DIR_PP/summary.json")
    echo "Fold ${F} 平均 Dice: $AVG_DICE"
  fi
done

echo "\n===== 全部fold验证评估完成 ====="
echo "结束时间: $(date)"

###################### 5) 汇总后处理版各折验证预测并评估（无泄漏） ######################
CV_PP_DIR="$nnUNet_results/$TASK_NAME/cv_val_pp"
rm -rf "$CV_PP_DIR"; mkdir -p "$CV_PP_DIR"
echo "\n=== 汇总各 Fold 的后处理版 val 预测到 $CV_PP_DIR ==="
for F in 0 1 2 3 4; do
  SRC="$nnUNet_results/$TASK_NAME/fold_${F}_val_pp"
  if [ -d "$SRC" ]; then
    find "$SRC" -maxdepth 1 -type f -name "*.nii.gz" -exec cp -n {} "$CV_PP_DIR" \;
  fi
done
echo "评估 CV 后处理版 验证 Dice (label=1) ..."
nnUNetv2_evaluate_simple "$LABELS_TR" "$CV_PP_DIR" -l 1 -o "$CV_PP_DIR/summary.json"
if command -v jq >/dev/null 2>&1; then
  jq -r '.per_case | to_entries[] | [.key, .value] | @csv' \
    "$CV_PP_DIR/summary.json" > "$CV_PP_DIR/summary.csv" && echo "已保存 $CV_PP_DIR/summary.csv"
fi

echo "\n===== 全流程完成（严格按各折独立验证集评估） ====="
echo "结束时间: $(date)"
  fi
done
echo "评估 CV 后处理版 验证 Dice (label=1) ..."
nnUNetv2_evaluate_simple "$LABELS_TR" "$CV_PP_DIR" -l 1 -o "$CV_PP_DIR/summary.json"
if command -v jq >/dev/null 2>&1; then
  jq -r '.per_case | to_entries[] | [.key, .value] | @csv' \
    "$CV_PP_DIR/summary.json" > "$CV_PP_DIR/summary.csv" && echo "已保存 $CV_PP_DIR/summary.csv"
fi

echo "\n===== 全流程完成（严格按各折独立验证集评估） ====="
echo "结束时间: $(date)"
