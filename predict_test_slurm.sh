#!/bin/bash
# SLURM 作业提交脚本 - HECKTOR2025 nnUNet 测试集推理 (Dataset843)

#SBATCH -p gpu_h20         # GPU 队列
#SBATCH -N 1               # 1 个节点
#SBATCH --gres=gpu:1       # 1 块 GPU
#SBATCH --cpus-per-task=8  # 8 CPU 核心
#SBATCH --mem=32G          # 32GB 内存
#SBATCH -J nnUNet_test843  # 作业名称
#SBATCH -t 24:00:00        # 最长运行时间 24 小时
#SBATCH -o %x.o%j          # 标准输出日志
#SBATCH -e %x.e%j          # 错误日志

# ========== 路径设置 ==========
export nnUNet_raw="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"
export nnUNet_preprocessed="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_preprocessed"
export nnUNet_results="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results"
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"

# 测试数据路径
TEST_INPUT_DIR="$CODE_DIR/test_data/images"
TEST_OUTPUT_DIR="$CODE_DIR/test_predictions"
TEST_REFERENCE_DIR="$CODE_DIR/test_data/labels"  # 如果有测试集标签

# 创建必要的目录
mkdir -p "$TEST_OUTPUT_DIR"
mkdir -p "$CODE_DIR/logs"

# ========== 加载环境 ==========
module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet

# ========== 日志捕获 ==========
LOG_FILE="$CODE_DIR/logs/test_inference_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# ========== 开始执行 ==========
echo "===== HECKTOR2025 nnUNet 测试集推理 (Dataset843) ====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# 使用所有fold的模型进行集成推理
echo "开始测试集推理..."
nnUNetv2_predict -i "$TEST_INPUT_DIR" \
    -o "$TEST_OUTPUT_DIR" \
    -d 843 \
    -c 3d_fullres \
    -f 0 1 2 3 4 \
    --save_probabilities

# 如果有测试集标签，计算测试集性能
if [ -d "$TEST_REFERENCE_DIR" ]; then
    echo "计算测试集性能指标..."
    nnUNetv2_evaluate_simple \
        "$TEST_REFERENCE_DIR" \
        "$TEST_OUTPUT_DIR" \
        -l 1
fi

echo "结束时间: $(date)"
echo "===== 推理结束 =====" 