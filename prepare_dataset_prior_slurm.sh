#!/bin/bash
# SLURM 作业提交脚本 - 准备包含位置先验的 Dataset730 (CT+Prior)

#SBATCH -p INTEL_6430         # CPU 队列，根据实际情况修改
#SBATCH -N 1                  # 1 个节点
#SBATCH --cpus-per-task=4     # 4 CPU 线程即可
#SBATCH --mem=32G             # 32 GB 内存
#SBATCH -J prep730            # 作业名称
#SBATCH -t 02:00:00           # 最长运行 2 小时
#SBATCH -o %x.o%j            # 标准输出日志
#SBATCH -e %x.e%j            # 错误日志

# ========== 路径设置 ==========
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
CT_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/ct"
LABEL_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/label"
PRIOR_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/prior"
RAW_BASE="/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw"

# ========== 加载环境 ==========
module load apps/anaconda3/2021.05   # 按需修改
source ~/.bashrc
conda activate nnunet

# ========== 日志捕获 ==========
mkdir -p "$CODE_DIR/logs"
LOG_FILE="$CODE_DIR/logs/prepare_dataset_prior_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# ========== 开始执行 ==========
echo "===== 准备 Dataset730_HECKTOR_GTVp_prior ====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"

cd "$CODE_DIR" || exit 1

python prepare_dataset.py \
    --ct_dir    "$CT_DIR" \
    --label_dir "$LABEL_DIR" \
    --prior_dir "$PRIOR_DIR" \
    --task_id   730 \
    --task_name HECKTOR_GTVp_prior \
    --raw_data_base "$RAW_BASE" \
    --use_symlink

STATUS=$?
if [ $STATUS -eq 0 ]; then
    echo "\n数据集准备完成！目录：$RAW_BASE/Dataset730_HECKTOR_GTVp_prior"
else
    echo "\n准备失败，ExitCode=$STATUS，请查看日志"
fi

echo "结束时间: $(date)"
echo "===== 任务结束 =====" 