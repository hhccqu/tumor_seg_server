#!/bin/bash
# SLURM 作业提交脚本 - 可视化 Dataset731 (GTVp + Prior) Fold 0 预测结果
# ------------------------------------------------------------
# 该脚本调用 visualize_val_pred_gtvp80.py 生成三幅对比图 (CT / GT / PRED)
# 并保存到指定输出目录。请确认 nnUNet 训练、预测已完成，且路径正确。
# ------------------------------------------------------------

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430           # CPU 队列，无 GPU 需求
#SBATCH -N 1                    # 1 个节点
#SBATCH --cpus-per-task=4       # 4 CPU 线程
#SBATCH --mem=8G                # 8 GB 内存
#SBATCH -J vis731_f0            # 作业名称
#SBATCH -t 01:00:00             # 预计 1 小时
#SBATCH -o %x.o%j              # stdout -> vis731_f0.o<JobID>
#SBATCH -e %x.e%j              # stderr -> vis731_f0.e<JobID>
############################################################

###################### 路径设置 ########################
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
CT_DIR="$CODE_DIR/nnUNet_raw/Dataset731_HECKTOR_GTVp_prior3/imagesTr"
GT_DIR="$CODE_DIR/nnUNet_raw/Dataset731_HECKTOR_GTVp_prior3/labelsTr"
# 如果您的预测结果目录名称不同，请相应修改
PRED_DIR="$CODE_DIR/nnUNet_results/Dataset731_HECKTOR_GTVp_prior3/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/validation"
OUT_DIR="$CODE_DIR/vis_val_fold0_731"   # 输出 PNG 保存的目录
############################################################

module load apps/anaconda3/2021.05  # 根据服务器环境调整
source ~/.bashrc
conda activate nnunet               # 需要 SimpleITK、matplotlib

mkdir -p "$OUT_DIR"
cd "$CODE_DIR" || exit 1

echo "===== 开始可视化 Dataset731 Fold0 预测 ====="

echo "CT 目录    : $CT_DIR"
echo "GT 目录    : $GT_DIR"
echo "预测目录    : $PRED_DIR"
echo "输出目录    : $OUT_DIR"

time python experiment_84/visualize_val_pred_gtvp80.py \
  --ct_dir "$CT_DIR" \
  --gt_dir "$GT_DIR" \
  --pred_dir "$PRED_DIR" \
  --out_dir "$OUT_DIR"

STATUS=$?
if [ $STATUS -eq 0 ]; then
  echo "\n✅ 可视化完成，结果已保存到 $OUT_DIR"
else
  echo "\n⚠️  可视化脚本退出码 $STATUS，请查看日志排查问题"
fi

echo "===== 作业结束 =====" 