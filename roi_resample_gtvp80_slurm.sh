#!/bin/bash -l
# roi_resample_gtvp80_slurm.sh - Crop+resample based on GTVp with per-axis margin (each side = 25% of tumour extent) and generate 3-axis visualizations

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition (edit if needed)
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=8      # CPU cores (adjust to your server)
#SBATCH --mem=48G              # memory
#SBATCH -J roi_gtvp80          # job name
#SBATCH -t 06:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"            # code base
CT_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled/ct"      # original CT
LABEL_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled/label" # original labels
OUT_RESAMPLED="/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25" # cropped & resampled output (per-axis +25% per side)
OUT_VIS="/public/home/lingshan/HECKTOR2025/roi_visualizations_gtvp_axis25" # 3-axis visualization output
#############################################################

module load apps/anaconda3/2021.05   # adjust to cluster modules
# 初始化 conda shell（非交互 Slurm 节点常见问题）
eval "$(conda shell.bash hook)" 2>/dev/null || true
source ~/.bashrc 2>/dev/null || true
conda activate nnunet                # env with SimpleITK, matplotlib, etc.

# 依赖快速自检，尽早失败
python -c "import sys; import SimpleITK as sitk; import matplotlib; print('Env OK:', sys.executable, 'SimpleITK', sitk.__version__)" || { \
  echo "[FATAL] 依赖检查失败：请在 env 'nnunet' 中安装 SimpleITK 与 matplotlib"; \
  echo "示例：conda install -n nnunet -c conda-forge simpleitk matplotlib"; \
  exit 3; \
}

mkdir -p "$PROJECT_DIR/logs" "$OUT_RESAMPLED" "$OUT_VIS"
LOG_FILE="$PROJECT_DIR/logs/roi_gtvp_axis25_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== ROI Resample (GTVp only, per-axis margin each side = 25% of tumour extent) ====="
cd "$PROJECT_DIR" || exit 1

# Step 1: Crop & resample based on GTVp (label=1)
python roi_resample_gtvp_only.py \
  --ct_dir "$CT_DIR" \
  --label_dir "$LABEL_DIR" \
  --output_dir "$OUT_RESAMPLED" \
  --target_spacing 1 1 1 \
  --margin_ratio 0.25 \
  --visualize

RESAMPLE_STATUS=$?
if [ $RESAMPLE_STATUS -ne 0 ]; then
  echo "Resample step failed (ExitCode=$RESAMPLE_STATUS). Abort."; exit 1; fi

echo "===== 3-Axis Visualization ====="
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
  echo "Visualization step failed (ExitCode=$VIS_STATUS)."; exit 2; fi

echo "===== Pipeline completed successfully ====="
echo "Resampled data: $OUT_RESAMPLED"
echo "Visualizations: $OUT_VIS" 