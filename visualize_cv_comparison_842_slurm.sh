#!/bin/bash
# 可视化 Dataset842 的 CV 验证预测（原始 vs 后处理）与 CT 叠加对比

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # CPU 队列
#SBATCH -N 1                   # 1 个节点
#SBATCH --cpus-per-task=4      # CPU 线程
#SBATCH --mem=8G               # 内存
#SBATCH -J vis842_cv           # 作业名称
#SBATCH -t 01:00:00            # 最长 1 小时
#SBATCH -o %x.o%j             # 标准输出
#SBATCH -e %x.e%j             # 错误输出
############################################################

PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
RAW_CT_DIR="$PROJECT_DIR/nnUNet_raw/Dataset842_HECKTOR_GTVp_frac70/imagesTr"
PRED_A_DIR="$PROJECT_DIR/nnUNet_results/Dataset842_HECKTOR_GTVp_frac70/cv_val"
PRED_B_DIR="$PROJECT_DIR/nnUNet_results/Dataset842_HECKTOR_GTVp_frac70/cv_val_pp"
OUT_DIR="$PROJECT_DIR/nnUNet_results/Dataset842_HECKTOR_GTVp_frac70/cv_visualizations"

module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

mkdir -p "$OUT_DIR"

python "$PROJECT_DIR/visualize_cv_comparison.py" \
  --ct_dir "$RAW_CT_DIR" \
  --pred_a "$PRED_A_DIR" \
  --pred_b "$PRED_B_DIR" \
  --out_dir "$OUT_DIR" \
  --window_level 40 400 \
  --dpi 150 \
  --alpha 0.5

echo "完成，可视化输出目录: $OUT_DIR"


