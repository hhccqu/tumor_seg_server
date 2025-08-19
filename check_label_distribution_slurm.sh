#!/bin/bash
# check_label_distribution_slurm.sh - 检查原始数据集中标签分布情况

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=4      # CPU cores
#SBATCH --mem=16G              # memory
#SBATCH -J label_check         # job name
#SBATCH -t 02:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"            # code base
CT_DIR="/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1"       # original CT
LABEL_DIR="/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1"    # original labels
OUTPUT_DIR="/public/home/lingshan/HECKTOR2025/label_analysis_task1"   # analysis output
#############################################################

module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

mkdir -p "$PROJECT_DIR/logs" "$OUTPUT_DIR"
LOG_FILE="$PROJECT_DIR/logs/label_check_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== 标签分布检查 ====="
echo "开始时间: $(date)"
cd "$PROJECT_DIR" || exit 1

# 检查输入目录是否存在
if [ ! -d "$CT_DIR" ]; then
    echo "错误: CT目录不存在: $CT_DIR"
    exit 1
fi

if [ ! -d "$LABEL_DIR" ]; then
    echo "错误: 标签目录不存在: $LABEL_DIR"
    exit 1
fi

echo "CT目录: $CT_DIR"
echo "标签目录: $LABEL_DIR"
echo "输出目录: $OUTPUT_DIR"

# 运行标签分布检查
python check_label_distribution.py \
  --ct_dir "$CT_DIR" \
  --label_dir "$LABEL_DIR" \
  --output_dir "$OUTPUT_DIR"

CHECK_STATUS=$?
if [ $CHECK_STATUS -ne 0 ]; then
    echo "标签检查失败 (ExitCode=$CHECK_STATUS)"
    exit 1
fi

echo "===== 检查完成 ====="
echo "结束时间: $(date)"
echo "结果保存在: $OUTPUT_DIR"
echo "日志文件: $LOG_FILE"

# 显示结果摘要
if [ -f "$OUTPUT_DIR/summary_statistics.txt" ]; then
    echo ""
    echo "=== 统计摘要 ==="
    cat "$OUTPUT_DIR/summary_statistics.txt"
fi 