#!/bin/bash
# slurm_quick_fix.sh - SLURM环境快速修复脚本

echo "===== SLURM环境快速修复 ====="
echo "开始时间: $(date)"

# 设置CUDA环境变量（参考nnunet环境）
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

echo "CUDA环境设置:"
echo "  CUDA_HOME: $CUDA_HOME"
echo "  CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# 激活conda环境
conda activate nnunet

echo ""
echo "=== 检查CUDA状态 ==="

# 检查CUDA驱动
if command -v nvidia-smi &> /dev/null; then
    echo "✓ nvidia-smi可用"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
else
    echo "✗ nvidia-smi不可用"
fi

# 检查PyTorch CUDA
echo ""
echo "PyTorch CUDA信息:"
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA版本: {torch.version.cuda}')"

if python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    echo "✓ CUDA可用"
    python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"
    python -c "import torch; print(f'GPU设备: {torch.cuda.get_device_name(0)}')"
else
    echo "⚠ CUDA不可用"
    echo "可能原因："
    echo "1. PyTorch是CPU版本"
    echo "2. CUDA驱动问题"
    echo "3. 服务器没有GPU"
fi

echo ""
echo "=== 安装缺失依赖 ==="

# 安装scikit-learn
echo "安装scikit-learn..."
pip install scikit-learn>=1.3.0

# 检查安装结果
python -c "import sklearn; print(f'✓ scikit-learn版本: {sklearn.__version__}')"

# 检查其他关键包
echo ""
echo "检查其他依赖:"
for pkg in "pandas" "opencv-python" "matplotlib" "tqdm" "joblib"; do
    if python -c "import $pkg" 2>/dev/null; then
        echo "✓ $pkg 已安装"
    else
        echo "✗ $pkg 未安装，正在安装..."
        pip install "$pkg"
    fi
done

echo ""
echo "=== 最终验证 ==="

# 检查所有关键包
PACKAGES=("torch" "monai" "numpy" "scipy" "nibabel" "SimpleITK" "sklearn" "pandas")
ALL_GOOD=true

for pkg in "${PACKAGES[@]}"; do
    if python -c "import $pkg" 2>/dev/null; then
        echo "✓ $pkg 已安装"
    else
        echo "✗ $pkg 未安装"
        ALL_GOOD=false
    fi
done

echo ""
if [ "$ALL_GOOD" = true ]; then
    echo "✓ SLURM环境修复完成！"
    echo ""
    echo "现在可以提交SLURM作业:"
    echo "  sbatch swin_unetr_server_train_slurm.sh"
else
    echo "✗ 环境修复存在问题"
    exit 1
fi

echo ""
echo "结束时间: $(date)"
