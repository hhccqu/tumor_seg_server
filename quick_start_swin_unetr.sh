#!/bin/bash
# quick_start_swin_unetr.sh - Swin UNETR快速启动脚本

echo "===== Swin UNETR 服务器训练快速启动 ====="
echo "开始时间: $(date)"

# 设置conda环境
CONDA_ENV="nnunet"
echo "使用conda环境: $CONDA_ENV"

# 检查conda环境是否存在
if ! conda env list | grep -q "^$CONDA_ENV "; then
    echo "错误: conda环境 '$CONDA_ENV' 不存在"
    echo "请先创建环境: conda create -n $CONDA_ENV python=3.8"
    exit 1
fi

# 激活conda环境
echo "激活conda环境: $CONDA_ENV"
source ~/.bashrc
conda activate $CONDA_ENV

# 检查当前目录
if [ ! -f "swin_unetr_server_train.py" ]; then
    echo "错误: 请在NNUNET_729目录下运行此脚本"
    exit 1
fi

# 检查数据目录
DATA_DIR="/public/home/lingshan/HECKTOR2025/roi_resampled_gtvp_axis25"
if [ ! -d "$DATA_DIR" ]; then
    echo "错误: 数据目录不存在: $DATA_DIR"
    echo "请先运行ROI重采样脚本生成训练数据"
    exit 1
fi

# 检查数据文件
ct_count=$(find "$DATA_DIR/ct" -name "*.nii.gz" | wc -l)
label_count=$(find "$DATA_DIR/label" -name "*.nii.gz" | wc -l)

echo "数据检查:"
echo "  CT文件数量: $ct_count"
echo "  标签文件数量: $label_count"

if [ "$ct_count" -eq 0 ] || [ "$label_count" -eq 0 ]; then
    echo "错误: 未找到训练数据文件"
    exit 1
fi

# 检查并安装依赖
echo ""
echo "=== 依赖检查和安装 ==="

# 检查requirements文件是否存在
if [ ! -f "swin_unetr_server_requirements.txt" ]; then
    echo "错误: 找不到依赖文件 swin_unetr_server_requirements.txt"
    exit 1
fi

# 检查关键依赖
echo "检查关键依赖..."
MISSING_DEPS=()

# 检查PyTorch
if ! python -c "import torch" 2>/dev/null; then
    MISSING_DEPS+=("torch")
else
    python -c "import torch; print(f'✓ PyTorch版本: {torch.__version__}')"
    python -c "import torch; print(f'✓ CUDA可用: {torch.cuda.is_available()}')"
fi

# 检查MONAI
if ! python -c "import monai" 2>/dev/null; then
    MISSING_DEPS+=("monai")
else
    python -c "import monai; print(f'✓ MONAI版本: {monai.__version__}')"
fi

# 检查其他关键包
for pkg in "numpy" "scipy" "nibabel" "SimpleITK" "scikit-learn"; do
    if ! python -c "import $pkg" 2>/dev/null; then
        MISSING_DEPS+=("$pkg")
    else
        echo "✓ $pkg 已安装"
    fi
done

# 如果有缺失的依赖，询问是否安装
if [ ${#MISSING_DEPS[@]} -gt 0 ]; then
    echo ""
    echo "发现缺失的依赖: ${MISSING_DEPS[*]}"
    read -p "是否安装缺失的依赖? (y/n): " install_choice
    
    if [[ $install_choice =~ ^[Yy]$ ]]; then
        echo "安装依赖..."
        pip install -r swin_unetr_server_requirements.txt
        
        # 再次检查安装结果
        echo ""
        echo "安装后检查:"
        for pkg in "${MISSING_DEPS[@]}"; do
            if python -c "import $pkg" 2>/dev/null; then
                echo "✓ $pkg 安装成功"
            else
                echo "✗ $pkg 安装失败"
            fi
        done
    else
        echo "跳过依赖安装，但可能影响训练"
    fi
else
    echo "✓ 所有依赖都已安装"
fi

# 创建输出目录
OUTPUT_DIR="/public/home/lingshan/HECKTOR2025/swin_unetr_server"
mkdir -p "$OUTPUT_DIR/models" "$OUTPUT_DIR/logs" "$OUTPUT_DIR/outputs"

echo ""
echo "输出目录: $OUTPUT_DIR"

# 询问用户选择
echo ""
echo "请选择训练模式:"
echo "1. 单次训练 (fold 0)"
echo "2. SLURM集群训练"
echo "3. 多折交叉验证 (0-4)"
echo "4. 测试模式 (小数据集)"

read -p "请输入选择 (1-4): " choice

case $choice in
    1)
        echo "开始单次训练..."
        python swin_unetr_server_train.py --fold 0
        ;;
    2)
        echo "提交SLURM作业..."
        sbatch swin_unetr_server_train_slurm.sh
        ;;
    3)
        echo "开始多折交叉验证..."
        for fold in {0..4}; do
            echo "提交fold $fold..."
            sbatch -J "swin_unetr_fold${fold}" \
                   --export=ALL,FOLD=${fold} \
                   swin_unetr_server_train_slurm.sh
        done
        ;;
    4)
        echo "开始测试模式..."
        python swin_unetr_server_train.py --fold 0 --debug
        ;;
    *)
        echo "无效选择"
        exit 1
        ;;
esac

echo ""
echo "训练任务已启动!"
echo "监控命令:"
echo "  - 查看作业状态: squeue -u \$USER"
echo "  - 查看日志: tail -f $OUTPUT_DIR/logs/training_*.log"
echo "  - 监控GPU: watch -n 1 nvidia-smi"
echo ""
echo "结束时间: $(date)"
