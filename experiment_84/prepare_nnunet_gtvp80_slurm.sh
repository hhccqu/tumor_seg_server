#!/bin/bash
# prepare_nnunet_gtvp80_slurm.sh - SLURM batch to convert roi_resampled_gtvp80 to nnUNet raw format

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430          # queue/partition (modify as needed)
#SBATCH -N 1                   # number of nodes
#SBATCH --cpus-per-task=4      # CPU cores
#SBATCH --mem=16G              # memory
#SBATCH -J prep_gtvp80         # job name
#SBATCH -t 01:00:00            # walltime
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
############################################################

###################### PATHS ########################
# Path to the Python script inside this project
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
SCRIPT="$PROJECT_DIR/experiment_84/prepare_nnunet_gtvp80.py"

# Source ROI-resampled data (update if path changes)
ROI_DIR="/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25"
CT_DIR="$ROI_DIR/ct"
LABEL_DIR="$ROI_DIR/label"

# Destination nnUNet raw directory
NNUNET_RAW_BASE="$PROJECT_DIR/nnUNet_raw"  # change if you keep raw data elsewhere

# Task parameters (new to avoid collision with previous run)
TASK_ID=843
TASK_NAME="HECKTOR_GTVp_axis25"
############################################################

module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

mkdir -p "$NNUNET_RAW_BASE"

python "$SCRIPT" \
  --ct_dir "$CT_DIR" \
  --label_dir "$LABEL_DIR" \
  --task_id "$TASK_ID" \
  --task_name "$TASK_NAME" \
  --raw_data_base "$NNUNET_RAW_BASE" \
  --use_symlink

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
  echo "Dataset preparation completed successfully.";
else
  echo "Dataset preparation failed with exit code $EXIT_CODE.";
fi 