#!/bin/bash
# visualize_roi_slurm.sh - SLURM job to visualize ROI resampled results

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition (edit as needed)
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=4      # CPU cores
#SBATCH --mem=16G              # memory
#SBATCH -J roi_visualize       # job name
#SBATCH -t 02:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"  # path where scripts live
CT_DIR="/public/home/lingshan/HECKTOR2025/roi_resampled/ct"    # input CT
LABEL_DIR="/public/home/lingshan/HECKTOR2025/roi_resampled/label" # input labels
OUT_DIR="/public/home/lingshan/HECKTOR2025/roi_visualizations"  # output root
#############################################################

module load apps/anaconda3/2021.05   # adjust for your cluster
source ~/.bashrc
conda activate nnunet               # env with SimpleITK, etc.

mkdir -p "$PROJECT_DIR/logs" "$OUT_DIR"
LOG_FILE="$PROJECT_DIR/logs/visualize_roi_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== ROI Visualization ====="
cd "$PROJECT_DIR" || exit 1

python visualize_roi_results.py \
  --ct_dir "$CT_DIR" \
  --label_dir "$LABEL_DIR" \
  --output_dir "$OUT_DIR" \
  --window_level 40 400 \
  --dpi 150 \
  --alpha 0.6

STATUS=$?
if [ $STATUS -eq 0 ]; then
  echo "\nVisualization completed successfully! Results in $OUT_DIR"
  echo "Generated files per case:"
  echo "  - {PID}_axial.png"
  echo "  - {PID}_sagittal.png" 
  echo "  - {PID}_coronal.png"
  echo "  - {PID}_summary.png (3x2 grid)"
else
  echo "\nVisualization failed (ExitCode=$STATUS). Check logs."
fi 