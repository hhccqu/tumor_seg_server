#!/bin/bash
# quick_fix.sh - 快速修复环境问题

echo "===== 快速修复环境问题 ====="

# 激活环境
conda activate nnunet

echo "安装缺失的scikit-learn..."
pip install scikit-learn>=1.3.0

echo "检查安装结果..."
python -c "import sklearn; print(f'✓ scikit-learn版本: {sklearn.__version__}')"

echo "检查CUDA状态..."
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'PyTorch CUDA版本: {torch.version.cuda}')"

echo "修复完成！"
