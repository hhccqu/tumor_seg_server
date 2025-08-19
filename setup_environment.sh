#!/bin/bash
# setup_environment.sh - Swin UNETR环境设置脚本

echo "===== Swin UNETR 环境设置 ====="
echo "开始时间: $(date)"

# 设置conda环境名称
CONDA_ENV="nnunet"

echo "目标conda环境: $CONDA_ENV"

# 检查conda是否可用
if ! command -v conda &> /dev/null; then
    echo "错误: conda未安装或不在PATH中"
    echo "请先安装Anaconda或Miniconda"
    exit 1
fi

# 检查环境是否存在
if conda env list | grep -q "^$CONDA_ENV "; then
    echo "✓ 找到conda环境: $CONDA_ENV"
else
    echo "✗ 未找到conda环境: $CONDA_ENV"
    echo "正在创建环境..."
    conda create -n $CONDA_ENV python=3.8 -y
    if [ $? -eq 0 ]; then
        echo "✓ 成功创建conda环境: $CONDA_ENV"
    else
        echo "✗ 创建conda环境失败"
        exit 1
    fi
fi

# 激活环境
echo "激活conda环境: $CONDA_ENV"
source ~/.bashrc
conda activate $CONDA_ENV

# 检查Python版本
PYTHON_VERSION=$(python --version 2>&1)
echo "Python版本: $PYTHON_VERSION"

# 检查requirements文件
if [ ! -f "swin_unetr_server_requirements.txt" ]; then
    echo "错误: 找不到依赖文件 swin_unetr_server_requirements.txt"
    exit 1
fi

# 安装依赖
echo ""
echo "=== 安装依赖 ==="
echo "正在安装Swin UNETR所需的依赖包..."

# 升级pip
pip install --upgrade pip

# 安装依赖
pip install -r swin_unetr_server_requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ 依赖安装成功"
else
    echo "✗ 依赖安装失败"
    exit 1
fi

# 验证安装
echo ""
echo "=== 验证安装 ==="

# 检查关键包
PACKAGES=("torch" "monai" "numpy" "scipy" "nibabel" "SimpleITK" "scikit-learn")
ALL_GOOD=true

for pkg in "${PACKAGES[@]}"; do
    if python -c "import $pkg" 2>/dev/null; then
        echo "✓ $pkg 已安装"
    else
        echo "✗ $pkg 未安装"
        ALL_GOOD=false
    fi
done

# 检查CUDA
if python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')" 2>/dev/null; then
    CUDA_AVAILABLE=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null)
    if [ "$CUDA_AVAILABLE" = "True" ]; then
        echo "✓ CUDA可用"
        python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"
    else
        echo "⚠ CUDA不可用，将使用CPU训练"
    fi
else
    echo "✗ 无法检查CUDA状态"
    ALL_GOOD=false
fi

# 检查MONAI版本
if python -c "import monai" 2>/dev/null; then
    MONAI_VERSION=$(python -c "import monai; print(monai.__version__)" 2>/dev/null)
    echo "✓ MONAI版本: $MONAI_VERSION"
else
    echo "✗ MONAI未安装"
    ALL_GOOD=false
fi

echo ""
if [ "$ALL_GOOD" = true ]; then
    echo "✓ 环境设置完成！"
    echo "现在可以运行训练脚本:"
    echo "  bash quick_start_swin_unetr.sh"
else
    echo "✗ 环境设置存在问题，请检查错误信息"
    exit 1
fi

echo ""
echo "结束时间: $(date)"
