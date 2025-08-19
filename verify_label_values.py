#!/usr/bin/env python3
"""验证标签文件中的值与可视化。
用法：python verify_label_values.py
"""
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# 读取示例标签文件
label_path = r"Z:\GTVpGTVnDATASET\NNUNET_729\example_label\CHUM-001__gtv (1).nii.gz"
img = nib.load(label_path)
data = img.get_fdata()

# 打印标签值信息
unique_values = np.unique(data)
print(f"\n标签文件中的值: {unique_values}")

# 找到非零值最多的切片
z_sums = np.sum(data > 0, axis=(0, 1))
best_z = np.argmax(z_sums)
slice_data = data[:, :, best_z]

# 创建可视化
plt.figure(figsize=(15, 5))

# 1. 显示原始标签值
plt.subplot(131)
plt.imshow(slice_data, cmap='gray')
plt.title(f'原始标签值\n(值={unique_values})')
plt.colorbar()

# 2. 显示标签1的位置（如果存在）
plt.subplot(132)
mask1 = slice_data == 1
if np.any(mask1):
    plt.imshow(mask1, cmap='Reds')
    plt.title('标签值=1的位置\n(红色)')
else:
    plt.title('没有标签值=1')

# 3. 显示标签2的位置（如果存在）
plt.subplot(133)
mask2 = slice_data == 2
if np.any(mask2):
    plt.imshow(mask2, cmap='Blues')
    plt.title('标签值=2的位置\n(蓝色)')
else:
    plt.title('没有标签值=2')

plt.tight_layout()
plt.savefig('label_verification.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n可视化结果已保存为 'label_verification.png'")
print("请查看图像确认:")
print("- 左图: 原始标签值分布")
print("- 中图: 标签值=1的位置 (红色)")
print("- 右图: 标签值=2的位置 (蓝色)") 