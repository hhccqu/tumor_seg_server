#!/bin/bash
# SLURM 作业提交脚本 - HECKTOR2025 nnUNet 数据预处理 (仅 GTVp)

#SBATCH -p INTEL_6430         # CPU 队列
#SBATCH -N 1                  # 1 个节点
#SBATCH --cpus-per-task=8     # 8 CPU 核心
#SBATCH --mem=64G             # 64 GB 内存，防止 OOM
#SBATCH -J nnUNet_preprocess  # 作业名称
#SBATCH -t 08:00:00           # 最长运行时间 8 小时
#SBATCH -o %x.o%j            # 标准输出日志
#SBATCH -e %x.e%j            # 错误日志

# ========== 路径设置 ==========
export nnUNet_raw="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"
export nnUNet_preprocessed="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_preprocessed"
export nnUNet_results="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results"
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"

# 创建必要的目录
mkdir -p "$CODE_DIR/logs"
mkdir -p "$nnUNet_preprocessed"
mkdir -p "$nnUNet_results"

# ========== 加载环境 ==========
module load apps/anaconda3/2021.05  # 根据服务器实际模块调整
source ~/.bashrc
conda activate nnunet  # 确保 nnunet 环境已安装

# ========== 日志捕获 ==========
LOG_FILE="$CODE_DIR/logs/preprocess_nnunet_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# ========== 开始执行 ==========
echo "===== HECKTOR2025 nnUNet 数据预处理（仅 GTVp）====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"

# 进入代码目录
cd "$CODE_DIR" || exit 1

# 检查数据集目录
echo "检查数据集目录..."
if [ ! -d "$nnUNet_raw/Dataset729_HECKTOR_GTVp" ]; then
    echo "错误: 找不到数据集目录 $nnUNet_raw/Dataset729_HECKTOR_GTVp"
    exit 1
fi

# 检查数据集完整性
echo "检查数据集文件..."
if [ ! -f "$nnUNet_raw/Dataset729_HECKTOR_GTVp/dataset.json" ]; then
    echo "错误: 找不到 dataset.json"
    exit 1
fi
if [ ! -d "$nnUNet_raw/Dataset729_HECKTOR_GTVp/imagesTr" ]; then
    echo "错误: 找不到 imagesTr 目录"
    exit 1
fi
if [ ! -d "$nnUNet_raw/Dataset729_HECKTOR_GTVp/labelsTr" ]; then
    echo "错误: 找不到 labelsTr 目录"
    exit 1
fi

# 运行预处理 (fingerprint+planning+cropping)
# -np 8 与 --cpus-per-task 保持一致；若内存仍不足可减小
echo "开始预处理..."
nnUNetv2_plan_and_preprocess -d 729 -c 3d_fullres -np 8 --verify_dataset_integrity
STATUS=$?

if [ $STATUS -eq 0 ]; then
    echo "\n预处理成功完成！"
    echo "预处理数据目录: $nnUNet_preprocessed/Dataset729_HECKTOR_GTVp"
else
    echo "\n警告: 预处理失败 (ExitCode=$STATUS)，请查看日志排查问题"
fi

echo "结束时间: $(date)"
echo "===== 预处理结束 =====" 