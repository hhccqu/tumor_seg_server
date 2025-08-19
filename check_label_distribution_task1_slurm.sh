#!/bin/bash
# check_label_distribution_task1_slurm.sh - 检查TASK1原始数据集中标签分布情况

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=4      # CPU cores
#SBATCH --mem=16G              # memory
#SBATCH -J label_check_task1   # job name
#SBATCH -t 02:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"            # code base
DATA_DIR="/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1"     # original data (CT + labels)
OUTPUT_DIR="/public/home/lingshan/HECKTOR2025/label_analysis_task1"   # analysis output
#############################################################

module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

mkdir -p "$PROJECT_DIR/logs" "$OUTPUT_DIR"
LOG_FILE="$PROJECT_DIR/logs/label_check_task1_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== TASK1标签分布检查 ====="
echo "开始时间: $(date)"
cd "$PROJECT_DIR" || exit 1

# 检查输入目录是否存在
if [ ! -d "$DATA_DIR" ]; then
    echo "错误: 数据目录不存在: $DATA_DIR"
    exit 1
fi

echo "数据目录: $DATA_DIR"
echo "输出目录: $OUTPUT_DIR"

# 显示目录内容概览
echo ""
echo "=== 目录内容概览 ==="
echo "CT文件数量: $(find "$DATA_DIR" -name "*__CT.nii.gz" | wc -l)"
echo "标签文件数量: $(find "$DATA_DIR" -name "*.nii.gz" ! -name "*__CT.nii.gz" | wc -l)"
echo "总文件数量: $(find "$DATA_DIR" -name "*.nii.gz" | wc -l)"

# 运行标签分布检查
python check_label_distribution.py \
  --ct_dir "$DATA_DIR" \
  --label_dir "$DATA_DIR" \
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

# 显示一些文件示例
echo ""
echo "=== 文件命名示例 ==="
echo "CT文件示例:"
find "$DATA_DIR" -name "*__CT.nii.gz" | head -3
echo ""
echo "标签文件示例:"
find "$DATA_DIR" -name "*.nii.gz" ! -name "*__CT.nii.gz" | head -3 