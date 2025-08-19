#!/bin/bash
# roi_resample_gtvp80_task1_slurm.sh - Crop+resample based on GTVp (80 mm min size) for TASK1 dataset

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition (edit if needed)
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=8      # CPU cores (adjust to your server)
#SBATCH --mem=48G              # memory
#SBATCH -J roi_gtvp80_task1    # job name
#SBATCH -t 06:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"            # code base
DATA_DIR="/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1"     # original data (CT + labels)
OUT_RESAMPLED="/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp80_task1" # cropped & resampled output
OUT_VIS="/public/home/lingshan/HECKTOR2025/roi_visualizations_gtvp80_task1" # 3-axis visualization output
#############################################################

module load apps/anaconda3/2021.05   # adjust to cluster modules
source ~/.bashrc
conda activate nnunet                # env with SimpleITK, matplotlib, etc.

mkdir -p "$PROJECT_DIR/logs" "$OUT_RESAMPLED" "$OUT_VIS"
LOG_FILE="$PROJECT_DIR/logs/roi_gtvp80_task1_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== ROI Resample (GTVp only, min 80 mm) - TASK1 Dataset ====="
echo "开始时间: $(date)"
cd "$PROJECT_DIR" || exit 1

# 检查输入目录是否存在
if [ ! -d "$DATA_DIR" ]; then
    echo "错误: 数据目录不存在: $DATA_DIR"
    exit 1
fi

echo "数据目录: $DATA_DIR"
echo "输出目录: $OUT_RESAMPLED"
echo "可视化目录: $OUT_VIS"

# 显示目录内容概览
echo ""
echo "=== 目录内容概览 ==="
echo "患者文件夹数量: $(find "$DATA_DIR" -maxdepth 1 -type d | grep -v "^$DATA_DIR$" | wc -l)"
echo "CT文件数量: $(find "$DATA_DIR" -name "*__CT.nii.gz" | wc -l)"
echo "标签文件数量: $(find "$DATA_DIR" -name "*.nii.gz" ! -name "*__CT.nii.gz" | wc -l)"
echo "总文件数量: $(find "$DATA_DIR" -name "*.nii.gz" | wc -l)"

# Step 1: Crop & resample based on GTVp (label=1)
echo ""
echo "===== 步骤1: 基于GTVp裁剪和重采样 ====="
python roi_resample_gtvp_only.py \
  --ct_dir "$DATA_DIR" \
  --label_dir "$DATA_DIR" \
  --output_dir "$OUT_RESAMPLED" \
  --target_spacing 1 1 1 \
  --margin_mm 20 20 20 \
  --min_size_mm 80 80 80 \
  --visualize

RESAMPLE_STATUS=$?
if [ $RESAMPLE_STATUS -ne 0 ]; then
  echo "重采样步骤失败 (ExitCode=$RESAMPLE_STATUS). 终止。"; exit 1; fi

echo "===== 步骤2: 三轴可视化 ====="
# Step 2: Generate axial/sagittal/coronal views with GTVp/GTVn distinction
python visualize_roi_results_multi.py \
  --ct_dir "$OUT_RESAMPLED/ct" \
  --label_dir "$OUT_RESAMPLED/label" \
  --output_dir "$OUT_VIS" \
  --window_level 40 400 \
  --dpi 150 \
  --alpha 0.6

VIS_STATUS=$?
if [ $VIS_STATUS -ne 0 ]; then
  echo "可视化步骤失败 (ExitCode=$VIS_STATUS)."; exit 2; fi

echo "===== 处理完成 ====="
echo "结束时间: $(date)"
echo "重采样数据: $OUT_RESAMPLED"
echo "可视化结果: $OUT_VIS"
echo "日志文件: $LOG_FILE"

# 显示处理结果统计
echo ""
echo "=== 处理结果统计 ==="
echo "重采样CT文件数量: $(find "$OUT_RESAMPLED/ct" -name "*.nii.gz" | wc -l)"
echo "重采样标签文件数量: $(find "$OUT_RESAMPLED/label" -name "*.nii.gz" | wc -l)"
echo "可视化图像数量: $(find "$OUT_VIS" -name "*.png" | wc -l)"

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
find "$OUT_VIS" -name "*.png" | head -3 