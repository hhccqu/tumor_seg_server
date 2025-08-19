#!/bin/bash
# swin_unetr_server_train_slurm.sh - Swin UNETR服务器训练脚本

###################### SLURM RESOURCES ######################
#SBATCH -p gpu_h20             # GPU队列（参考正常工作的脚本）
#SBATCH -N 1                   # nodes
#SBATCH --cpus-per-task=8      # CPU cores
#SBATCH --mem=32G              # memory（调整为与正常脚本一致）
#SBATCH --gres=gpu:1           # GPU
#SBATCH -J swin_unetr_train    # job name
#SBATCH -t 72:00:00            # walltime (3 days)
#SBATCH -o %x.o%j              # stdout
#SBATCH -e %x.e%j              # stderr
#############################################################

###################### PATHS ########################
PROJECT_DIR="/public/home/lingshan/HECKTOR2025/NNUNET_729"            # code base
DATA_DIR="/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25" # ROI重采样后的数据
OUTPUT_DIR="/public/home/lingshan/HECKTOR2025/swin_unetr_server"      # 输出目录
#############################################################

# 加载环境模块
module load apps/anaconda3/2021.05
source ~/.bashrc

# 激活conda环境
conda activate nnunet

# 检查环境
echo "当前Python环境: $(which python)"
echo "当前conda环境: $CONDA_DEFAULT_ENV"

# 创建必要的目录
mkdir -p "$PROJECT_DIR/logs" "$OUTPUT_DIR/outputs" "$OUTPUT_DIR/models" "$OUTPUT_DIR/logs"

# 设置日志文件
LOG_FILE="$PROJECT_DIR/logs/swin_unetr_train_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== Swin UNETR 服务器训练 ====="
echo "开始时间: $(date)"
echo "作业名称: $SLURM_JOB_NAME"
echo "作业ID: $SLURM_JOB_ID"
echo "节点: $(hostname)"
echo "GPU: $CUDA_VISIBLE_DEVICES"

cd "$PROJECT_DIR" || exit 1

# 检查数据目录
if [ ! -d "$DATA_DIR" ]; then
    echo "错误: 数据目录不存在: $DATA_DIR"
    echo "请先运行ROI重采样脚本生成训练数据"
    exit 1
fi

echo "数据目录: $DATA_DIR"
echo "输出目录: $OUTPUT_DIR"

# 检查数据文件
echo ""
echo "=== 数据检查 ==="
ct_count=$(find "$DATA_DIR/ct" -name "*.nii.gz" | wc -l)
label_count=$(find "$DATA_DIR/label" -name "*.nii.gz" | wc -l)
echo "CT文件数量: $ct_count"
echo "标签文件数量: $label_count"

if [ "$ct_count" -eq 0 ] || [ "$label_count" -eq 0 ]; then
    echo "错误: 未找到训练数据文件"
    exit 1
fi

# 检查GPU
echo ""
echo "=== GPU信息 ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits

# 环境检查和依赖安装
echo ""
echo "=== 环境检查 ==="

# 检查CUDA驱动
echo "CUDA驱动信息:"
nvidia-smi --query-gpu=driver_version --format=csv,noheader

# 检查PyTorch和CUDA
echo ""
echo "PyTorch信息:"
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA版本: {torch.version.cuda}')"
python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"

if python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    echo "✓ CUDA可用，GPU训练模式"
    python -c "import torch; print(f'GPU设备: {torch.cuda.get_device_name(0)}')"
else
    echo "⚠ CUDA不可用，将使用CPU训练（会很慢）"
fi

# 检查必要的Python包
echo ""
echo "Python包检查:"
python -c "import monai; print(f'✓ MONAI版本: {monai.__version__}')" || echo "✗ MONAI未安装"
python -c "import nibabel; print('✓ Nibabel已安装')" || echo "✗ Nibabel未安装"
python -c "import sklearn; print('✓ scikit-learn已安装')" || echo "✗ scikit-learn未安装"

# 安装缺失的依赖
echo ""
echo "=== 安装缺失依赖 ==="
MISSING_DEPS=()

# 检查scikit-learn
if ! python -c "import sklearn" 2>/dev/null; then
    MISSING_DEPS+=("scikit-learn")
fi

# 检查其他关键包
for pkg in "pandas" "opencv-python" "matplotlib" "tqdm"; do
    if ! python -c "import $pkg" 2>/dev/null; then
        MISSING_DEPS+=("$pkg")
    fi
done

if [ ${#MISSING_DEPS[@]} -gt 0 ]; then
    echo "安装缺失的依赖: ${MISSING_DEPS[*]}"
    for pkg in "${MISSING_DEPS[@]}"; do
        pip install "$pkg"
    done
else
    echo "✓ 所有依赖都已安装"
fi

# 开始训练
echo ""
echo "===== 开始训练 ====="

# 训练第0折（可以根据需要修改fold参数）
python swin_unetr_server_train.py --fold 0

TRAIN_STATUS=$?
if [ $TRAIN_STATUS -ne 0 ]; then
    echo "训练失败 (ExitCode=$TRAIN_STATUS)"
    exit 1
fi

echo "===== 训练完成 ====="
echo "结束时间: $(date)"
echo "结果保存在: $OUTPUT_DIR"
echo "日志文件: $LOG_FILE"

# 显示训练结果
echo ""
echo "=== 训练结果 ==="
echo "模型文件:"
find "$OUTPUT_DIR/models" -name "*.pth" | head -5

echo ""
echo "日志文件:"
find "$OUTPUT_DIR/logs" -name "*.log" | head -3

# 显示GPU使用情况
echo ""
echo "=== 最终GPU状态 ==="
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader,nounits
