#!/bin/bash
# fix_environment.sh - 修复Swin UNETR环境问题

echo "===== 修复Swin UNETR环境问题 ====="
echo "开始时间: $(date)"

# 设置conda环境名称
CONDA_ENV="nnunet"

echo "目标conda环境: $CONDA_ENV"

# 激活环境
echo "激活conda环境: $CONDA_ENV"
source ~/.bashrc
conda activate $CONDA_ENV

# 检查Python版本
PYTHON_VERSION=$(python --version 2>&1)
echo "Python版本: $PYTHON_VERSION"

echo ""
echo "=== 修复缺失的依赖 ==="

# 安装缺失的scikit-learn
echo "安装scikit-learn..."
pip install scikit-learn>=1.3.0

# 检查其他可能缺失的包
MISSING_PACKAGES=()
for pkg in "scikit-learn" "pandas" "opencv-python" "Pillow" "matplotlib" "einops" "timm" "tqdm" "joblib"; do
    if ! python -c "import $pkg" 2>/dev/null; then
        MISSING_PACKAGES+=("$pkg")
    fi
done

if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then
    echo "发现其他缺失的包: ${MISSING_PACKAGES[*]}"
    echo "正在安装..."
    for pkg in "${MISSING_PACKAGES[@]}"; do
        pip install "$pkg"
    done
fi

echo ""
echo "=== 检查CUDA问题 ==="

# 检查PyTorch安装
echo "检查PyTorch安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"

# 检查CUDA可用性
CUDA_AVAILABLE=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null)
echo "CUDA可用性: $CUDA_AVAILABLE"

if [ "$CUDA_AVAILABLE" = "False" ]; then
    echo ""
    echo "⚠ CUDA不可用，可能的原因："
    echo "1. 服务器没有GPU"
    echo "2. CUDA驱动未安装"
    echo "3. PyTorch安装的是CPU版本"
    
    # 检查是否有GPU
    if command -v nvidia-smi &> /dev/null; then
        echo ""
        echo "检测到nvidia-smi，正在检查GPU状态..."
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits
    else
        echo "未检测到nvidia-smi，可能没有GPU或驱动未安装"
    fi
    
    # 检查PyTorch是否支持CUDA
    TORCH_CUDA_AVAILABLE=$(python -c "import torch; print(torch.version.cuda)" 2>/dev/null)
    if [ "$TORCH_CUDA_AVAILABLE" = "None" ]; then
        echo "当前PyTorch是CPU版本，需要重新安装CUDA版本"
        echo ""
        read -p "是否重新安装支持CUDA的PyTorch? (y/n): " reinstall_choice
        
        if [[ $reinstall_choice =~ ^[Yy]$ ]]; then
            echo "卸载当前PyTorch..."
            pip uninstall torch torchvision torchaudio -y
            
            echo "安装CUDA版本的PyTorch..."
            # 根据服务器CUDA版本选择合适的PyTorch版本
            # 这里使用通用的CUDA 11.8版本，可能需要根据实际情况调整
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
            
            echo "重新检查CUDA..."
            python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
            python -c "import torch; print(f'CUDA版本: {torch.version.cuda}')"
        fi
    else
        echo "PyTorch支持CUDA (版本: $TORCH_CUDA_AVAILABLE)，但CUDA不可用"
        echo "可能是驱动问题或GPU被其他进程占用"
    fi
else
    echo "✓ CUDA可用"
    python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"
    python -c "import torch; print(f'当前GPU: {torch.cuda.get_device_name(0)}')"
fi

echo ""
echo "=== 最终验证 ==="

# 检查所有关键包
PACKAGES=("torch" "monai" "numpy" "scipy" "nibabel" "SimpleITK" "scikit-learn" "pandas" "opencv-python" "matplotlib")
ALL_GOOD=true

for pkg in "${PACKAGES[@]}"; do
    if python -c "import $pkg" 2>/dev/null; then
        echo "✓ $pkg 已安装"
    else
        echo "✗ $pkg 未安装"
        ALL_GOOD=false
    fi
done

# 检查MONAI版本
if python -c "import monai" 2>/dev/null; then
    MONAI_VERSION=$(python -c "import monai; print(monai.__version__)" 2>/dev/null)
    echo "✓ MONAI版本: $MONAI_VERSION"
fi

echo ""
if [ "$ALL_GOOD" = true ]; then
    echo "✓ 环境修复完成！"
    echo ""
    echo "现在可以运行训练脚本:"
    echo "  bash quick_start_swin_unetr.sh"
    
    if [ "$CUDA_AVAILABLE" = "False" ]; then
        echo ""
        echo "⚠ 注意: CUDA不可用，训练将使用CPU（会很慢）"
        echo "建议: 检查GPU驱动或联系系统管理员"
    fi
else
    echo "✗ 环境修复存在问题，请检查错误信息"
    exit 1
fi

echo ""
echo "结束时间: $(date)"
