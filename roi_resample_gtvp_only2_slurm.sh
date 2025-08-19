#!/bin/bash
# roi_resample_gtvp_only2_slurm.sh - Crop+resample based on GTVp (50 mm min size, 15 mm margin) and generate 3-axis visualizations

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition (edit if needed)
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=8      # CPU cores (adjust to your server)
#SBATCH --mem=48G              # memory
#SBATCH -J roi_gtvp_only2      # job name
#SBATCH -t 06:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"            # code base
DATA_DIR="/public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1"     # original data (CT + labels)
OUT_RESAMPLED="/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_only2_task1" # cropped & resampled output
OUT_VIS="/public/home/lingshan/HECKTOR2025/roi_visualizations_gtvp_only2_task1" # 3-axis visualization output
#############################################################

module load apps/anaconda3/2021.05   # adjust to cluster modules
source ~/.bashrc
conda activate nnunet                # env with SimpleITK, matplotlib, etc.

mkdir -p "$PROJECT_DIR/logs" "$OUT_RESAMPLED" "$OUT_VIS"
LOG_FILE="$PROJECT_DIR/logs/roi_gtvp_only2_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== ROI Resample (GTVp only, min 50 mm, margin 15 mm) ====="
cd "$PROJECT_DIR" || exit 1

# Step 1: Crop & resample based on GTVp (label=1) with updated parameters
python roi_resample_gtvp_only2.py \
  --ct_dir "$DATA_DIR" \
  --label_dir "$DATA_DIR" \
  --output_dir "$OUT_RESAMPLED" \
  --target_spacing 1 1 1 \
  --margin_mm 15 15 15 \
  --min_size_mm 50 50 50 \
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