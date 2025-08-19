#!/bin/bash
# SLURM 作业提交脚本 - 可视化 Dataset840 Fold 0 预测 (GTVp)

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430           # CPU 队列，无 GPU 需求
#SBATCH -N 1                    # 1 个节点
#SBATCH --cpus-per-task=4       # 4 线程
#SBATCH --mem=8G                # 8 GB 内存
#SBATCH -J vis840_f0            # 作业名称
#SBATCH -t 01:00:00             # 预计 1 小时
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
############################################################

###################### 路径设置 ########################
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
CT_DIR="$CODE_DIR/nnUNet_raw/Dataset840_HECKTOR_GTVp80/imagesTr"
GT_DIR="$CODE_DIR/nnUNet_raw/Dataset840_HECKTOR_GTVp80/labelsTr"
PRED_DIR="$CODE_DIR/nnUNet_results/Dataset840_HECKTOR_GTVp80/fold_0_val"
OUT_DIR="$CODE_DIR/vis_val_fold0"
############################################################

module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet  # 需要 SimpleITK, matplotlib

cd "$CODE_DIR" || exit 1

python experiment_84/visualize_val_pred_gtvp80.py \
  --ct_dir "$CT_DIR" \
  --gt_dir "$GT_DIR" \
  --pred_dir "$PRED_DIR" \
  --out_dir "$OUT_DIR"

echo "可视化完成，结果在 $OUT_DIR" 