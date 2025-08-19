@echo off
REM setup_environment.bat - Swin UNETR环境设置脚本 (Windows版本)

echo ===== Swin UNETR 环境设置 =====
echo 开始时间: %date% %time%

REM 设置conda环境名称
set CONDA_ENV=nnunet

echo 目标conda环境: %CONDA_ENV%

REM 检查conda是否可用
conda --version >nul 2>&1
if errorlevel 1 (
    echo 错误: conda未安装或不在PATH中
    echo 请先安装Anaconda或Miniconda
    pause
    exit /b 1
)

REM 检查环境是否存在
conda env list | findstr /C:"%CONDA_ENV% " >nul
if errorlevel 1 (
    echo 未找到conda环境: %CONDA_ENV%
    echo 正在创建环境...
    conda create -n %CONDA_ENV% python=3.8 -y
    if errorlevel 1 (
        echo 创建conda环境失败
        pause
        exit /b 1
    ) else (
        echo 成功创建conda环境: %CONDA_ENV%
    )
) else (
    echo 找到conda环境: %CONDA_ENV%
)

REM 激活环境
echo 激活conda环境: %CONDA_ENV%
call conda activate %CONDA_ENV%

REM 检查Python版本
python --version
if errorlevel 1 (
    echo 错误: Python不可用
    pause
    exit /b 1
)

REM 检查requirements文件
if not exist "swin_unetr_server_requirements.txt" (
    echo 错误: 找不到依赖文件 swin_unetr_server_requirements.txt
    pause
    exit /b 1
)

REM 安装依赖
echo.
echo === 安装依赖 ===
echo 正在安装Swin UNETR所需的依赖包...

REM 升级pip
pip install --upgrade pip

REM 安装依赖
pip install -r swin_unetr_server_requirements.txt

if errorlevel 1 (
    echo 依赖安装失败
    pause
    exit /b 1
) else (
    echo 依赖安装成功
)

REM 验证安装
echo.
echo === 验证安装 ===

REM 检查关键包
python -c "import torch" 2>nul && echo ✓ torch 已安装 || echo ✗ torch 未安装
python -c "import monai" 2>nul && echo ✓ monai 已安装 || echo ✗ monai 未安装
python -c "import numpy" 2>nul && echo ✓ numpy 已安装 || echo ✗ numpy 未安装
python -c "import scipy" 2>nul && echo ✓ scipy 已安装 || echo ✗ scipy 未安装
python -c "import nibabel" 2>nul && echo ✓ nibabel 已安装 || echo ✗ nibabel 未安装
python -c "import SimpleITK" 2>nul && echo ✓ SimpleITK 已安装 || echo ✗ SimpleITK 未安装
python -c "import sklearn" 2>nul && echo ✓ scikit-learn 已安装 || echo ✗ scikit-learn 未安装

REM 检查CUDA
python -c "import torch; print('CUDA可用:', torch.cuda.is_available())" 2>nul
if errorlevel 1 (
    echo 无法检查CUDA状态
) else (
    python -c "import torch; print('GPU数量:', torch.cuda.device_count())" 2>nul
)

REM 检查MONAI版本
python -c "import monai; print('MONAI版本:', monai.__version__)" 2>nul

echo.
echo ✓ 环境设置完成！
echo 现在可以运行训练脚本:
echo   python swin_unetr_server_train.py --fold 0
echo.
echo 结束时间: %date% %time%
pause
