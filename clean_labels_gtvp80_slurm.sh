#!/bin/bash
# SLURM 作业提交脚本 - 清洗 Dataset840 标签 (移除 label 2)

###################### SLURM RESOURCES ######################
#SBATCH -p INTEL_6430           # CPU 队列，无 GPU 需求
#SBATCH -N 1                    # 1 个节点
#SBATCH --cpus-per-task=4       # 4 CPU 线程
#SBATCH --mem=8G                # 8 GB 内存
#SBATCH -J clean_lbl_840        # 作业名称
#SBATCH -t 01:00:00             # 预计 1 小时
#SBATCH -o %x.o%j              # 标准输出日志
#SBATCH -e %x.e%j              # 错误日志
############################################################

###################### 路径设置 ########################
CODE_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"
DATASET_LABEL_DIR="$CODE_DIR/nnUNet_raw/Dataset840_HECKTOR_GTVp80/labelsTr"
############################################################

module load apps/anaconda3/2021.05   # 如有需要修改
source ~/.bashrc
conda activate nnunet

cd "$CODE_DIR" || exit 1

echo "===== 清洗 Dataset840 标签 (仅保留 0/1) ====="
echo "作业 ID: $SLURM_JOB_ID | 节点: $(hostname)"
echo "开始时间: $(date)"

echo "标签目录: $DATASET_LABEL_DIR"
python experiment_84/clean_labels_gtvp80.py --dataset_dir "$DATASET_LABEL_DIR" --make_backup
STATUS=$?

if [ $STATUS -eq 0 ]; then
  echo "\n标签清洗完成，随后可重新运行预处理。"
else
  echo "\n脚本执行失败 (ExitCode=$STATUS)，请查看日志。"
fi

echo "结束时间: $(date)" 