#!/bin/bash
# SLURM 作业提交脚本 - 训练 Dataset731 fold0 (CT+Prior)

#SBATCH -p gpu_h20
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -J nnUNet_f0_731
#SBATCH -t 48:00:00
#SBATCH -o %x.o%j
#SBATCH -e %x.e%j

export nnUNet_raw="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"
export nnUNet_preprocessed="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_preprocessed"
export nnUNet_results="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results"
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"

module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

mkdir -p "$CODE_DIR/logs"
LOG="$CODE_DIR/logs/train_731_f0_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "===== 训练 Dataset731 fold0 ====="
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

cd "$CODE_DIR" || exit 1
nnUNetv2_train 731 3d_fullres 0

# 推理+评估
nnUNetv2_predict -i "$nnUNet_raw/Dataset731_HECKTOR_GTVp_prior3/imagesTr" \
                 -o "$nnUNet_results/Dataset731_HECKTOR_GTVp_prior3/fold0_val" \
                 -d 731 -c 3d_fullres -f 0 --save_probabilities

nnUNetv2_evaluate_simple \
    "$nnUNet_raw/Dataset731_HECKTOR_GTVp_prior3/labelsTr" \
    "$nnUNet_results/Dataset731_HECKTOR_GTVp_prior3/fold0_val" -l 1

echo "End: $(date)"
echo "===== fold0 训练完成 ====="