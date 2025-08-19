#!/bin/bash -l
# SLURM 作业：清洗 Dataset843 标签，将非 {0,1} 的值重置为 0

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # CPU 队列
#SBATCH -N 1                   # 1 个节点
#SBATCH --cpus-per-task=2      # 2 CPU 线程
#SBATCH --mem=8G               # 8 GB 内存
#SBATCH -J clean_lbl_843       # 作业名称
#SBATCH -t 00:20:00            # 最长 20 分钟
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
############################################################

PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
LABELS_DIR="$PROJECT_DIR/nnUNet_raw/Dataset843_HECKTOR_GTVp_axis25/labelsTr"

module load apps/anaconda3/2021.05
eval "$(conda shell.bash hook)" 2>/dev/null || true
source ~/.bashrc 2>/dev/null || true
conda activate nnunet

mkdir -p "$PROJECT_DIR/logs"
LOG_FILE="$PROJECT_DIR/logs/clean_labels_843_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== 清洗 Dataset843 标签（仅保留 {0,1}）====="
echo "作业 ID: $SLURM_JOB_ID | 节点: $(hostname)"
echo "开始时间: $(date)"

python "$PROJECT_DIR/experiment_84/clean_labels_gtvp80.py" \
  --dataset_dir "$LABELS_DIR" \
  --make_backup

EXIT_CODE=$?
echo "结束时间: $(date)"
exit $EXIT_CODE

