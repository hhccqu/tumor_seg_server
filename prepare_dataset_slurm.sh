#!/bin/bash
# SLURM 作业提交脚本 - 生成 nnUNet 数据集 Task729 (prepare_dataset.py)

######################## 资源申请 ########################
#SBATCH -p INTEL_6430          # CPU 队列（示例）
#SBATCH -N 1                   # 1 个节点
#SBATCH --cpus-per-task=4      # 4 CPU 线程即可
#SBATCH --mem=16G              # 内存
#SBATCH -J nnUNet_prepare      # 作业名称
#SBATCH -t 01:00:00            # 最长 1 小时
#SBATCH -o %x.o%j             # 标准输出日志
#SBATCH -e %x.e%j             # 错误日志
##########################################################

# ========== 路径设置 ==========
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
CT_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/ct"
LABEL_DIR="/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/label"

export nnUNet_raw="$PROJECT_DIR/nnUNet_raw"
mkdir -p "$PROJECT_DIR/logs"
mkdir -p "$nnUNet_raw"

# ========== 加载环境 ==========
module load apps/anaconda3/2021.05   # 根据实际情况修改
source ~/.bashrc
conda activate nnunet                # 环境内应安装 prepare_dataset 依赖

# ========== 日志捕获 ==========
LOG_FILE="$PROJECT_DIR/logs/prepare_dataset_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# ========== 开始执行 ==========
TASK_ID=729
TASK_NAME="HECKTOR_GTVpGTVn"

echo "===== 生成 nnUNet 数据集 Task$TASK_ID ====="
echo "作业 ID: $SLURM_JOB_ID, 节点: $(hostname)"
echo "开始时间: $(date)"

cd "$PROJECT_DIR" || exit 1

python prepare_dataset.py \
    --ct_dir "$CT_DIR" \
    --label_dir "$LABEL_DIR" \
    --task_id "$TASK_ID" \
    --task_name "$TASK_NAME" \
    --raw_data_base "$nnUNet_raw" \
    --use_symlink
STATUS=$?

if [ $STATUS -eq 0 ]; then
    echo "\n数据集生成成功！目录: $nnUNet_raw/Task${TASK_ID}_${TASK_NAME}"
else
    echo "\n警告: prepare_dataset 失败 (ExitCode=$STATUS)"
fi

echo "结束时间: $(date)"
echo "===== 任务结束 =====" 