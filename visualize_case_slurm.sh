#!/bin/bash
# SLURM 作业提交脚本 - 可视化 CT + Prior + Label 三平面

#SBATCH -p INTEL_6430          # CPU 队列
#SBATCH -N 1                   # 1 节点
#SBATCH --cpus-per-task=2      # 少量 CPU 即可
#SBATCH --mem=8G               # 8GB 内存
#SBATCH -J viz_case            # 作业名称
#SBATCH -t 00:30:00            # 30 分钟
#SBATCH -o %x.o%j              # 标准输出
#SBATCH -e %x.e%j              # 错误输出

# ========== 参数 ==========
CASE_ID=$1   # 如 CHUM-001
DATASET_DIR=$2  # 如 /.../nnUNet_raw/Dataset731_HECKTOR_GTVp_prior3

if [ -z "$CASE_ID" ] || [ -z "$DATASET_DIR" ]; then
    echo "用法: sbatch visualize_case_slurm.sh <CASE_ID> <DATASET_DIR>"
    exit 1
fi

# ========== 环境 ==========
module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet   # 需 matplotlib nibabel 等

# ========== 日志 ==========
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
mkdir -p "$CODE_DIR/logs"
LOG_FILE="$CODE_DIR/logs/viz_${CASE_ID}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== 可视化 $CASE_ID ====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"

cd "$CODE_DIR" || exit 1
python visualize_case.py --case_id "$CASE_ID" --dataset_dir "$DATASET_DIR" --save

echo "结束时间: $(date)"
echo "===== 可视化完成，图片已保存至数据集目录 =====" 