#!/bin/bash
# SLURM 作业提交脚本 - 生成GTVp位置先验图

#SBATCH -p INTEL_6430         # CPU 队列
#SBATCH -N 1                  # 1 个节点
#SBATCH --cpus-per-task=4     # 4 CPU 核心
#SBATCH --mem=32G             # 32GB 内存
#SBATCH -J generate_prior     # 作业名称
#SBATCH -t 02:00:00           # 最长运行时间 2 小时
#SBATCH -o %x.o%j            # 标准输出日志
#SBATCH -e %x.e%j            # 错误日志

# ========== 路径设置 ==========
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"

# ========== 加载环境 ==========
module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet  # 确保环境中安装了 nibabel, scipy

# ========== 日志捕获 ==========
LOG_FILE="$CODE_DIR/logs/generate_prior_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$CODE_DIR/logs"
exec > >(tee -a "$LOG_FILE") 2>&1

# ========== 开始执行 ==========
echo "===== 生成GTVp位置先验图 ====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"

cd "$CODE_DIR"

# 运行生成脚本
python generate_prior_map.py

echo "结束时间: $(date)"
echo "===== 生成完成 =====" 