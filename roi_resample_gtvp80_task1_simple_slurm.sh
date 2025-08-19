#!/bin/bash
# roi_resample_gtvp80_task1_simple_slurm.sh - 简化的TASK1数据集ROI重采样

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=8      # CPU cores
#SBATCH --mem=48G              # memory
#SBATCH -J roi_gtvp80_simple   # job name
#SBATCH -t 06:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"            # code base
DATA_DIR="/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1"     # original data
OUT_RESAMPLED="/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp80_task1_simple" # output
#############################################################

module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

mkdir -p "$PROJECT_DIR/logs" "$OUT_RESAMPLED"
LOG_FILE="$PROJECT_DIR/logs/roi_gtvp80_simple_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== TASK1数据集ROI重采样 (简化版) ====="
echo "开始时间: $(date)"
cd "$PROJECT_DIR" || exit 1

# 检查输入目录是否存在
if [ ! -d "$DATA_DIR" ]; then
    echo "错误: 数据目录不存在: $DATA_DIR"
    exit 1
fi

echo "数据目录: $DATA_DIR"
echo "输出目录: $OUT_RESAMPLED"

# 显示目录内容概览
echo ""
echo "=== 目录内容概览 ==="
echo "患者文件夹数量: $(find "$DATA_DIR" -maxdepth 1 -type d | grep -v "^$DATA_DIR$" | wc -l)"
echo "CT文件数量: $(find "$DATA_DIR" -name "*__CT.nii.gz" | wc -l)"
echo "标签文件数量: $(find "$DATA_DIR" -name "*.nii.gz" ! -name "*__CT.nii.gz" | wc -l)"
echo "总文件数量: $(find "$DATA_DIR" -name "*.nii.gz" | wc -l)"

# 运行简化的ROI重采样
echo ""
echo "===== 运行ROI重采样 ====="
python roi_resample_gtvp_task1_simple.py \
  --data_dir "$DATA_DIR" \
  --output_dir "$OUT_RESAMPLED" \
  --target_spacing 1 1 1 \
  --margin_mm 20 20 20 \
  --min_size_mm 80 80 80 \
  --visualize

RESAMPLE_STATUS=$?
if [ $RESAMPLE_STATUS -ne 0 ]; then
  echo "ROI重采样失败 (ExitCode=$RESAMPLE_STATUS). 终止。"; exit 1; fi

echo "===== 处理完成 ====="
echo "结束时间: $(date)"
echo "重采样数据: $OUT_RESAMPLED"
echo "日志文件: $LOG_FILE"

# 显示处理结果统计
echo ""
echo "=== 处理结果统计 ==="
echo "重采样CT文件数量: $(find "$OUT_RESAMPLED/ct" -name "*.nii.gz" | wc -l)"
echo "重采样标签文件数量: $(find "$OUT_RESAMPLED/label" -name "*.nii.gz" | wc -l)"
echo "可视化图像数量: $(find "$OUT_RESAMPLED/visualizations" -name "*.png" | wc -l)"

# 显示一些文件示例
echo ""
echo "=== 输出文件示例 ==="
echo "重采样CT文件示例:"
find "$OUT_RESAMPLED/ct" -name "*.nii.gz" | head -3
echo ""
echo "重采样标签文件示例:"
find "$OUT_RESAMPLED/label" -name "*.nii.gz" | head -3
echo ""
echo "可视化文件示例:"
find "$OUT_RESAMPLED/visualizations" -name "*.png" | head -3 