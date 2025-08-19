#!/bin/bash
# roi_resample_slurm.sh - SLURM job to crop+resample by GTVp ROI with visualization

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition (edit as needed)
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=4      # CPU cores
#SBATCH --mem=32G              # memory
#SBATCH -J roi_resample        # job name
#SBATCH -t 04:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"  # path where scripts live
CT_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled/ct"    # input CT
LABEL_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled/label" # input labels
OUT_DIR="/public/home/lingshan/HECKTOR2025/roi_resampled"  # output root
#############################################################

module load apps/anaconda3/2021.05   # adjust for your cluster
source ~/.bashrc
conda activate nnunet               # env with SimpleITK, etc.

mkdir -p "$PROJECT_DIR/logs" "$OUT_DIR"
LOG_FILE="$PROJECT_DIR/logs/roi_resample_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== ROI resample (GTVp) ====="
cd "$PROJECT_DIR" || exit 1

python roi_resample_by_gtvp.py \
  --ct_dir "$CT_DIR" \
  --label_dir "$LABEL_DIR" \
  --output_dir "$OUT_DIR" \
  --target_spacing 1 1 1 \
  --margin_mm 20 20 20 \
  --visualize

STATUS=$?
if [ $STATUS -eq 0 ]; then
  echo "\nROI resample completed successfully! Output in $OUT_DIR"
else
  echo "\nROI resample failed (ExitCode=$STATUS). Check logs."
fi 