#!/bin/bash
# SLURM 作业提交脚本 - 准备 HECKTOR2025 测试数据

#SBATCH -p INTEL_6430         # CPU 队列
#SBATCH -N 1                  # 1 个节点
#SBATCH --cpus-per-task=4     # 4 CPU 核心
#SBATCH --mem=16G             # 16GB 内存
#SBATCH -J prepare_test       # 作业名称
#SBATCH -t 01:00:00           # 最长运行时间 1 小时
#SBATCH -o %x.o%j            # 标准输出日志
#SBATCH -e %x.e%j            # 错误日志

# ========== 路径设置 ==========
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
TEST_CT_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/test/ct"  # 测试集CT目录
TEST_LABEL_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/test/label"  # 测试集标签目录
TEST_PROCESSED_DIR="$CODE_DIR/test_data"

# 创建必要的目录
mkdir -p "$CODE_DIR/logs"
mkdir -p "$TEST_PROCESSED_DIR/images"
mkdir -p "$TEST_PROCESSED_DIR/labels"  # 如果有测试集标签

# ========== 加载环境 ==========
module load apps/anaconda3/2021.05  # 根据实际情况修改
source ~/.bashrc
conda activate nnunet  # 确保环境中有需要的包

# ========== 日志捕获 ==========
LOG_FILE="$CODE_DIR/logs/prepare_test_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# ========== 开始执行 ==========
echo "===== 准备 HECKTOR2025 测试数据 ====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"

cd "$CODE_DIR"

# 准备测试集CT图像
echo "准备测试集CT图像..."
python prepare_test_dataset.py \
    --ct_dir "$TEST_CT_DIR" \
    --output_dir "$TEST_PROCESSED_DIR/images" \
    --use_symlink

# 如果有测试集标签，也进行处理
if [ -d "$TEST_LABEL_DIR" ]; then
    echo "准备测试集标签..."
    python prepare_test_dataset.py \
        --ct_dir "$TEST_LABEL_DIR" \
        --output_dir "$TEST_PROCESSED_DIR/labels" \
        --use_symlink
fi

echo "结束时间: $(date)"
echo "===== 准备完成 =====" 