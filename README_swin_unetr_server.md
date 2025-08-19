# Swin UNETR 服务器训练指南 - GTVp专用版本

本指南介绍如何在服务器上运行Swin UNETR模型进行GTVp分割训练（仅分割原发性肿瘤，不考虑淋巴结转移）。

## 文件结构

```
NNUNET_729/
├── swin_unetr_server_config.py          # 服务器配置文件
├── swin_unetr_server_train.py           # 主训练脚本
├── swin_unetr_server_data_loader.py     # 数据加载器
├── swin_unetr_server_model.py           # 模型定义
├── swin_unetr_server_utils.py           # 工具函数
├── swin_unetr_server_train_slurm.sh     # SLURM训练脚本
├── swin_unetr_server_requirements.txt   # 依赖文件
└── README_swin_unetr_server.md          # 本文件
```

## 环境准备

### 1. 自动环境设置（推荐）

```bash
# 运行环境设置脚本
bash setup_environment.sh
```

这个脚本会：
- 检查并创建`nnunet` conda环境
- 安装所有必需的依赖包
- 验证安装是否成功

### 2. 手动环境设置

```bash
# 激活conda环境
conda activate nnunet

# 安装依赖
pip install -r swin_unetr_server_requirements.txt
```

### 3. SLURM环境设置

```bash
# 运行SLURM环境修复脚本
bash slurm_quick_fix.sh
```

这个脚本会：
- 设置正确的CUDA环境变量
- 检查PyTorch CUDA支持
- 安装缺失的依赖包
- 验证环境配置

### 2. 检查GPU环境

```bash
# 检查CUDA可用性
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"

# 检查MONAI
python -c "import monai; print(f'MONAI版本: {monai.__version__}')"
```

## 数据准备

确保ROI重采样后的数据已经准备好：

```bash
# 检查数据目录
ls /public/home/lingshan/HECKTOR2025/roi_resampled_gtvp80_task1_simple/
# 应该包含:
# - ct/ (CT文件)
# - label/ (标签文件)
```

## 训练步骤

### 1. 单次训练

```bash
# 直接运行训练脚本
python swin_unetr_server_train.py --fold 0
```

### 2. SLURM集群训练

```bash
# 1. 首先修复SLURM环境（如果需要）
bash slurm_quick_fix.sh

# 2. 提交SLURM作业
sbatch swin_unetr_server_train_slurm.sh

# 3. 查看作业状态
squeue -u $USER

# 4. 查看作业日志
tail -f slurm-*.out
```

### 3. 多折交叉验证

```bash
# 训练不同折的模型
for fold in {0..4}; do
    sbatch -J "swin_unetr_fold${fold}" \
           --export=ALL,FOLD=${fold} \
           swin_unetr_server_train_slurm.sh
done
```

## 配置说明

### 主要配置参数

- **数据路径**: 使用ROI重采样后的TASK1数据
- **模型配置**: Swin UNETR with 48M参数
- **训练参数**: 
  - Batch size: 2 (服务器GPU内存更大)
  - Learning rate: 5e-5
  - Epochs: 1000
  - Early stopping: 50 epochs patience

### 黑名单患者

配置文件中包含了问题患者的黑名单，这些患者会被自动排除在训练之外。

## 输出文件

训练完成后，会在以下目录生成文件：

```
/public/home/lingshan/HECKTOR2025/swin_unetr_server/
├── models/
│   ├── best_model_fold0.pth          # 最佳模型
│   ├── checkpoint_fold0_epoch50.pth  # 定期检查点
│   └── ...
├── logs/
│   ├── training_20250101_120000.log  # 训练日志
│   └── ...
└── outputs/
    └── (其他输出文件)
```

## 监控训练

### 1. 查看日志

```bash
# 实时查看训练日志
tail -f /public/home/lingshan/HECKTOR2025/swin_unetr_server/logs/training_*.log
```

### 2. 检查GPU使用

```bash
# 监控GPU使用情况
watch -n 1 nvidia-smi
```

### 3. 检查作业状态

```bash
# 查看SLURM作业状态
squeue -u $USER
```

## 故障排除

### 常见问题

1. **内存不足**
   - 减少batch_size
   - 减少roi_size
   - 启用gradient accumulation

2. **CUDA错误**
   - 检查GPU驱动
   - 清理GPU缓存
   - 重启作业

3. **数据加载错误**
   - 检查数据路径
   - 验证文件格式
   - 检查文件权限

### 调试模式

```bash
# 使用较小的数据集进行测试
python swin_unetr_server_train.py --fold 0 --debug
```

## 性能优化

### 1. 数据加载优化

- 使用CacheDataset缓存数据
- 增加num_workers
- 启用pin_memory

### 2. 训练优化

- 使用混合精度训练(AMP)
- 启用梯度裁剪
- 使用checkpoint节省内存

### 3. 内存优化

- 定期清理GPU缓存
- 使用gradient accumulation
- 调整batch size

## 模型评估

训练完成后，可以使用以下脚本评估模型：

```bash
# 评估最佳模型
python swin_unetr_server_evaluate.py \
    --model_path /public/home/lingshan/HECKTOR2025/swin_unetr_server/models/best_model_fold0.pth \
    --data_dir /public/home/lingshan/HECKTOR2025/roi_resampled_gtvp80_task1_simple
```

## 注意事项

1. **数据备份**: 确保重要数据有备份
2. **资源监控**: 定期检查磁盘空间和GPU使用
3. **日志管理**: 定期清理旧日志文件
4. **模型保存**: 重要检查点要单独备份

## 联系信息

如有问题，请检查：
1. 训练日志文件
2. SLURM作业输出
3. 系统资源使用情况
