#!/bin/bash
# SLURM 作业提交脚本 - 转换标签（移除 GTVn）

#SBATCH -p INTEL_6430         # CPU 队列
#SBATCH -N 1                  # 1 个节点
#SBATCH --cpus-per-task=4     # 4 CPU 核心足够了
#SBATCH --mem=16G             # 16GB 内存足够了
#SBATCH -J convert_labels     # 作业名称
#SBATCH -t 01:00:00           # 最长运行时间 1 小时
#SBATCH -o %x.o%j            # 标准输出日志
#SBATCH -e %x.e%j            # 错误日志

# ========== 路径设置 ==========
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"

# ========== 加载环境 ==========
module load apps/anaconda3/2021.05
source ~/.bashrc
conda activate nnunet  # 确保环境中安装了 nibabel

# ========== 开始执行 ==========
echo "===== 开始转换标签（移除 GTVn）====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"

cd "$CODE_DIR"

# 运行转换脚本
python convert_labels.py

echo "结束时间: $(date)"
echo "===== 转换结束 =====" 