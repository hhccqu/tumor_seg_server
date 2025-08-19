#!/bin/bash
# roi_resample_gtvp80_slurm.sh - Crop+resample based on GTVp (80 mm min size) and generate 3-axis visualizations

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
OUT_RESAMPLED="/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp80" # cropped & resampled output
OUT_VIS="/public/home/lingshan/HECKTOR2025/roi_visualizations_gtvp80" # 3-axis visualization output
#############################################################

module load apps/anaconda3/2021.05   # adjust to cluster modules
source ~/.bashrc
conda activate nnunet                # env with SimpleITK, matplotlib, etc.

mkdir -p "$PROJECT_DIR/logs" "$OUT_RESAMPLED" "$OUT_VIS"
LOG_FILE="$PROJECT_DIR/logs/roi_gtvp80_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== ROI Resample (GTVp only, min 80 mm) ====="
cd "$PROJECT_DIR" || exit 1

# Step 1: Crop & resample based on GTVp (label=1)
python roi_resample_gtvp_only.py \
  --ct_dir "$CT_DIR" \
  --label_dir "$LABEL_DIR" \
  --output_dir "$OUT_RESAMPLED" \
  --target_spacing 1 1 1 \
  --margin_mm 20 20 20 \
  --min_size_mm 80 80 80 \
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