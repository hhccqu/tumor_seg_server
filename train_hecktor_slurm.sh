#!/bin/bash
# SLURM 作业提交脚本 - HECKTOR2025 nnUNet 训练 (GTVp)

#SBATCH -p gpu_h20         # GPU 队列（根据实际情况修改）
#SBATCH -N 1               # 1 个节点
#SBATCH --gres=gpu:1       # 1 块 GPU
#SBATCH --cpus-per-task=8  # 8 CPU 核心
#SBATCH --mem=32G          # 32GB 内存
#SBATCH -J nnUNet_train    # 作业名称
#SBATCH -t 72:00:00        # 最长运行时间 72 小时
#SBATCH -o %x.o%j         # 标准输出日志
#SBATCH -e %x.e%j         # 错误日志


# ========== 路径设置 ==========
export nnUNet_raw="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"
export nnUNet_preprocessed="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_preprocessed"
export nnUNet_results="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results"
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"

# 创建必要的目录
mkdir -p "$CODE_DIR/logs"
mkdir -p "$nnUNet_results"

# ========== 加载环境 ==========
module load apps/anaconda3/2021.05  # 根据实际情况修改
source ~/.bashrc
conda activate nnunet  # 确保已安装 nnUNet v2

# ========== 日志捕获 ==========
LOG_FILE="$CODE_DIR/logs/train_nnunet_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# ========== 开始执行 ==========
echo "===== HECKTOR2025 nnUNet 训练（GTVp）====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# 进入代码目录
cd "$CODE_DIR" || exit 1

# 训练所有 5 个 fold
for FOLD in 0 1 2 3 4; do
    echo "\n=== 开始训练 Fold ${FOLD} ==="
    nnUNetv2_train 729 3d_fullres ${FOLD}
    TRAIN_STATUS=$?
    
    if [ $TRAIN_STATUS -ne 0 ]; then
        echo "警告: Fold ${FOLD} 训练失败 (ExitCode=${TRAIN_STATUS})"
        continue
    fi
    
    echo "Fold ${FOLD} 训练完成"
    
    # 在验证集上进行推理
    echo "在验证集上进行推理..."
    nnUNetv2_predict -d 729 -i "$nnUNet_raw/Dataset729_HECKTOR_GTVp/imagesTr" \
        -o "$nnUNet_results/Dataset729_HECKTOR_GTVp/fold_${FOLD}_validation" \
        -f ${FOLD} -c 3d_fullres --save_probabilities
    
    # 计算验证集指标
    echo "计算验证集指标..."
    nnUNetv2_evaluate_simple "$nnUNet_raw/Dataset729_HECKTOR_GTVp/labelsTr" \
        "$nnUNet_results/Dataset729_HECKTOR_GTVp/fold_${FOLD}_validation" \
        -l 1
done

# 训练完成后进行集成
echo "\n=== 所有 Fold 训练完成，进行集成 ==="
nnUNetv2_ensemble -i "$nnUNet_results/Dataset729_HECKTOR_GTVp/fold_0_validation" \
    "$nnUNet_results/Dataset729_HECKTOR_GTVp/fold_1_validation" \
    "$nnUNet_results/Dataset729_HECKTOR_GTVp/fold_2_validation" \
    "$nnUNet_results/Dataset729_HECKTOR_GTVp/fold_3_validation" \
    "$nnUNet_results/Dataset729_HECKTOR_GTVp/fold_4_validation" \
    -o "$nnUNet_results/Dataset729_HECKTOR_GTVp/ensemble_validation" \
    -np 8

# 计算集成后的指标
echo "计算集成后的验证集指标..."
nnUNetv2_evaluate_simple "$nnUNet_raw/Dataset729_HECKTOR_GTVp/labelsTr" \
    "$nnUNet_results/Dataset729_HECKTOR_GTVp/ensemble_validation" \
    -l 1

echo "\n训练与评估全部完成！"
echo "结束时间: $(date)"
echo "===== 训练结束 =====" 