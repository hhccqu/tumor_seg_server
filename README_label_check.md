# 标签分布检查工具

这个工具用于检查原始数据集中每个样本的标签分布情况，统计GTVp（标签1）和GTVn（标签2）的存在情况。

## 支持的数据集格式

### 格式1: 分离目录结构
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

### 格式2: TASK1原始数据集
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

### 1. `check_label_distribution.py` - 完整分析脚本
- **功能**: 详细分析每个样本的标签分布
- **输出**: 
  - `detailed_label_analysis.csv`: 详细分析结果
  - `label_distribution_analysis.png`: 可视化图表
  - `summary_statistics.txt`: 统计摘要

### 2. `quick_label_check.py` - 快速检查脚本（格式1）
- **功能**: 快速检查标签分布（简化版本）
- **输出**: `quick_label_check.csv`: 基本统计结果

### 3. `quick_label_check_task1.py` - 快速检查脚本（格式2）
- **功能**: 专门针对TASK1数据集的快速检查
- **输出**: `quick_label_check_task1.csv`: 基本统计结果

### 4. `check_label_distribution_slurm.sh` - SLURM集群脚本（格式1）
- **功能**: 在服务器上运行完整分析

### 5. `check_label_distribution_task1_slurm.sh` - SLURM集群脚本（格式2）
- **功能**: 专门针对TASK1数据集的完整分析

## 使用方法

### 格式1: 分离目录结构

#### 本地快速检查
```bash
python quick_label_check.py \
  --ct_dir /path/to/ct \
  --label_dir /path/to/label \
  --output_file quick_results.csv
```

#### 服务器完整分析
```bash
# 提交SLURM作业
sbatch check_label_distribution_slurm.sh
```

#### 手动运行完整分析
```bash
python check_label_distribution.py \
  --ct_dir /public/home/lingshan/HECKTOR2025/halfbody_resampled/ct \
  --label_dir /public/home/lingshan/HECKTOR2025/halfbody_resampled/label \
  --output_dir /public/home/lingshan/HECKTOR2025/label_analysis
```

### 格式2: TASK1原始数据集

#### 本地快速检查
```bash
python quick_label_check_task1.py \
  --data_dir /public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1 \
  --output_file quick_results_task1.csv
```

#### 服务器完整分析
```bash
# 提交SLURM作业
sbatch check_label_distribution_task1_slurm.sh
```

#### 手动运行完整分析
```bash
python check_label_distribution.py \
  --ct_dir /public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1 \
  --label_dir /public/home/lingshan/HECKTOR2025/HECKTOR_TASK_1/TASK1 \
  --output_dir /public/home/lingshan/HECKTOR2025/label_analysis_task1
```

## 输出结果说明

### 统计指标
- **总样本数**: 所有可处理的样本数量
- **GTVp存在样本数**: 包含标签1（GTVp）的样本数量
- **GTVn存在样本数**: 包含标签2（GTVn）的样本数量
- **GTVp+GTVn都存在样本数**: 同时包含两种标签的样本数量
- **只有GTVp样本数**: 只包含GTVp的样本数量
- **只有GTVn样本数**: 只包含GTVn的样本数量
- **无标签样本数**: 不包含任何标签的样本数量

### 体积统计
- **平均体积**: 各标签的平均体积（mm³）
- **体积标准差**: 体积的变异程度
- **最小/最大体积**: 体积范围

### 可视化图表
1. **饼图**: 显示标签分布比例
2. **柱状图**: 显示各类型样本数量
3. **直方图**: 显示GTVp和GTVn的体积分布

## 预期结果

根据HECKTOR数据集的特点，预期结果应该显示：
- 大部分样本同时包含GTVp和GTVn
- 少数样本可能只有GTVp或只有GTVn
- GTVp通常比GTVn体积更大
- 所有样本都应该至少包含一种标签

## 注意事项

1. **文件命名**: 确保CT和标签文件按 `{PID}__CT.nii.gz` 和 `{PID}__gtv.nii.gz` 格式命名
2. **内存需求**: 完整分析需要较多内存，建议在服务器上运行
3. **时间**: 快速检查约需几分钟，完整分析约需10-30分钟（取决于样本数量）
4. **错误处理**: 脚本会自动跳过损坏的文件并记录错误信息

## 故障排除

### 常见问题
1. **缺少标签文件**: 检查文件命名是否一致
2. **内存不足**: 减少并发处理或使用快速检查脚本
3. **权限问题**: 确保有读取输入目录和写入输出目录的权限

### 调试建议
1. 先运行快速检查脚本验证基本功能
2. 检查日志文件中的错误信息
3. 确认输入路径正确且文件存在 