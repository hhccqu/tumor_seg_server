#!/bin/bash
# SLURM 作业提交脚本 - 预处理 Dataset843 (GTVp, axis25)

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430         # CPU 队列，根据服务器情况调整
#SBATCH -N 1                  # 1 个节点
#SBATCH --cpus-per-task=8     # 8 CPU 线程
#SBATCH --mem=64G             # 64 GB 内存
#SBATCH -J nnUNet_preprocess_843  # 作业名称
#SBATCH -t 08:00:00           # 预计 8 小时
#SBATCH -o %x.o%j            # 标准输出日志
#SBATCH -e %x.e%j            # 错误日志
############################################################

###################### 路径设置 ########################
# 按照您已有的目录环境填写
export nnUNet_raw="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"
export nnUNet_preprocessed="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_preprocessed"
export nnUNet_results="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_results"
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
############################################################

mkdir -p "$CODE_DIR/logs" "$nnUNet_preprocessed" "$nnUNet_results"

###################### 加载环境 ########################
module load apps/anaconda3/2021.05   # 如有需要修改
source ~/.bashrc
conda activate nnunet               # 确保已安装 nnUNet v2

###################### 日志捕获 ########################
LOG_FILE="$CODE_DIR/logs/preprocess_843_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== nnUNet 预处理 Dataset843 (GTVp, axis25) ====="
echo "作业 ID: $SLURM_JOB_ID | 节点: $(hostname)"
echo "开始时间: $(date)"

echo "切换到代码目录 $CODE_DIR"
cd "$CODE_DIR" || exit 1

echo "开始 nnUNet 计划与预处理 ..."
# -np 8 与 --cpus-per-task 保持一致
nnUNetv2_plan_and_preprocess -d 843 -c 3d_fullres -np 8 --verify_dataset_integrity
STATUS=$?

if [ $STATUS -eq 0 ]; then
  echo "\n预处理完成！"
  echo "预处理数据目录: $nnUNet_preprocessed/Dataset843_HECKTOR_GTVp_axis25"
else
  echo "\n预处理失败 (ExitCode=$STATUS)，请检查日志"
fi

echo "结束时间: $(date)"
echo "===== 预处理脚本结束 =====" 