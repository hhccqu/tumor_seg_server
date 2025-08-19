# ROI重采样工具

这个工具用于基于GTVp（标签1）对CT和标签数据进行ROI裁剪和重采样，专门针对头颈部肿瘤数据。

## 功能说明

### 主要功能
1. **基于GTVp的ROI计算**: 只考虑GTVp（标签值1）计算边界框，忽略GTVn（标签值2）
2. **边界框扩展**: 添加20mm边距确保包含周围组织
3. **最小尺寸保证**: 确保裁剪区域不小于80mm
4. **图像重采样**: 统一到1mm体素间距
5. **可视化输出**: 生成中间切片的重叠图像

### 支持的数据集格式

#### 格式1: 分离目录结构
- **CT文件**: `{PID}__CT.nii.gz`
- **标签文件**: `{PID}__gtv.nii.gz`
- **目录结构**: 
  ```
  ct_dir/
  ├── CHUM-001__CT.nii.gz
  ├── CHUM-002__CT.nii.gz
  └── ...
  label_dir/
  ├── CHUM-001__gtv.nii.gz
  ├── CHUM-002__gtv.nii.gz
  └── ...
  ```

#### 格式2: TASK1原始数据集
- **CT文件**: `{PID}__CT.nii.gz`
- **标签文件**: `{PID}.nii.gz`
- **目录结构**: 
  ```
  data_dir/
  ├── CHUM-001/
  │   ├── CHUM-001__CT.nii.gz
  │   └── CHUM-001.nii.gz
  ├── CHUM-002/
  │   ├── CHUM-002__CT.nii.gz
  │   └── CHUM-002.nii.gz
  └── ...
  ```

## 文件说明

### 核心脚本
- **`roi_resample_gtvp_only.py`**: 主要的ROI重采样脚本
  - 支持两种数据集格式
  - 基于GTVp计算边界框
  - 添加边距和最小尺寸限制
  - 重采样到指定体素间距

### SLURM集群脚本
- **`roi_resample_gtvp80_slurm.sh`**: 原始数据集的处理脚本
- **`roi_resample_gtvp80_task1_slurm.sh`**: TASK1数据集的处理脚本

## 使用方法

### 格式1: 分离目录结构

#### 手动运行
```bash
python roi_resample_gtvp_only.py \
  --ct_dir /path/to/ct \
  --label_dir /path/to/label \
  --output_dir /path/to/output \
  --target_spacing 1 1 1 \
  --margin_mm 20 20 20 \
  --min_size_mm 80 80 80 \
  --visualize
```

#### 服务器运行
```bash
sbatch roi_resample_gtvp80_slurm.sh
```

### 格式2: TASK1原始数据集

#### 手动运行
```bash
python roi_resample_gtvp_only.py \
  --ct_dir /public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1 \
  --label_dir /public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1 \
  --output_dir /public/home/lingshan/HECKTOR2025/roi_resampled_gtvp80_task1 \
  --target_spacing 1 1 1 \
  --margin_mm 20 20 20 \
  --min_size_mm 80 80 80 \
  --visualize
```

#### 服务器运行
```bash
sbatch roi_resample_gtvp80_task1_slurm.sh
```

## 参数说明

### 必需参数
- `--ct_dir`: CT数据目录路径
- `--label_dir`: 标签数据目录路径
- `--output_dir`: 输出目录路径

### 可选参数
- `--target_spacing`: 目标体素间距 (默认: 1 1 1 mm)
- `--margin_mm`: 边界框边距 (默认: 20 20 20 mm)
- `--min_size_mm`: 最小尺寸限制 (默认: 80 80 80 mm)
- `--visualize`: 是否生成可视化图像

## 输出结果

### 目录结构
```
output_dir/
├── ct/                    # 重采样后的CT文件
│   ├── CHUM-001__CT.nii.gz
│   ├── CHUM-002__CT.nii.gz
│   └── ...
├── label/                 # 重采样后的标签文件
│   ├── CHUM-001__gtv.nii.gz
│   ├── CHUM-002__gtv.nii.gz
│   └── ...
├── visualizations/        # 可视化图像（如果启用）
│   ├── CHUM-001.png
│   ├── CHUM-002.png
│   └── ...
└── bounding_boxes.csv     # 边界框信息
```

### 输出文件说明
1. **重采样CT**: 裁剪并重采样到1mm体素间距
2. **重采样标签**: 保持标签值，使用最近邻插值
3. **可视化图像**: 中间切片的CT和标签重叠显示
4. **边界框信息**: 每个样本的边界框坐标和尺寸

## 处理流程

### 步骤1: ROI计算
1. 读取标签文件，提取GTVp（标签值1）的坐标
2. 计算GTVp的边界框
3. 添加20mm边距
4. 确保最小尺寸不小于80mm
5. 限制在原始图像范围内

### 步骤2: 裁剪和重采样
1. 根据边界框裁剪CT和标签图像
2. 使用BSpline插值重采样CT图像
3. 使用最近邻插值重采样标签图像
4. 保存重采样结果

### 步骤3: 可视化（可选）
1. 生成中间切片的可视化图像
2. 显示CT和标签的重叠效果

## 技术特点

### 插值策略
- **CT图像**: BSpline插值（平滑，保持图像质量）
- **标签图像**: 最近邻插值（保持标签值不变）

### 坐标系统
- 所有计算都在物理坐标空间（毫米）
- 正确处理SimpleITK的坐标系统转换

### 质量控制
- 最小尺寸保证确保足够的ROI大小
- 边界框限制防止超出图像范围
- 详细的处理日志和错误处理

## 注意事项

1. **内存需求**: 处理大图像需要足够内存（建议48GB）
2. **时间**: 处理时间取决于样本数量和图像大小
3. **文件命名**: 确保CT和标签文件命名格式正确
4. **GTVp要求**: 只处理包含GTVp的样本，没有GTVp的样本会被跳过

## 故障排除

### 常见问题
1. **缺少GTVp**: 检查标签文件是否包含标签值1
2. **内存不足**: 减少并发处理或增加内存分配
3. **文件不匹配**: 检查CT和标签文件的命名是否一致

### 调试建议
1. 先运行标签检查脚本验证数据
2. 检查日志文件中的错误信息
3. 确认输入路径正确且文件存在 