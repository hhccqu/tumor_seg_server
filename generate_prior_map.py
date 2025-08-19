import os
import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter

def create_prior_map(labels_dir, output_dir, sigma=10):
    """
    为每个病例创建GTVp的位置先验图
    labels_dir: 标签目录
    output_dir: 输出目录
    sigma: 高斯模糊的标准差
    """
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 收集所有标签
    all_labels = []
    label_files = sorted(list(labels_dir.glob("*.nii.gz")))
    print("正在读取所有标签文件...")
    
    # 首先读取所有标签以计算统计信息
    for label_file in tqdm(label_files):
        img = nib.load(str(label_file))
        data = img.get_fdata()
        # 只保留GTVp（标签值1）
        gtvp_mask = (data == 1).astype(float)
        all_labels.append(gtvp_mask)
        
    all_labels = np.array(all_labels)
    
    # 计算平均位置图
    print("计算平均位置先验图...")
    avg_prior = np.mean(all_labels, axis=0)
    
    # 应用高斯平滑
    print(f"应用高斯平滑 (sigma={sigma})...")
    smoothed_prior = gaussian_filter(avg_prior, sigma=sigma)
    
    # 归一化到[0,1]
    smoothed_prior = (smoothed_prior - smoothed_prior.min()) / (smoothed_prior.max() - smoothed_prior.min())
    
    # 为每个病例生成先验图
    print("为每个病例生成先验图...")
    for label_file in tqdm(label_files):
        # 读取原始图像以获取元数据
        img = nib.load(str(label_file))
        
        # 创建先验图（与原图相同的元数据）
        prior_img = nib.Nifti1Image(smoothed_prior, img.affine, img.header)
        
        # 生成输出文件名（将CT替换为prior）
        out_name = label_file.name.replace('__gtv.nii.gz', '__prior.nii.gz')
        out_path = output_dir / out_name
        
        # 保存先验图
        nib.save(prior_img, str(out_path))
    
    print("完成！")
    print(f"先验图已保存到: {output_dir}")

if __name__ == "__main__":
    # 设置路径
    labels_dir = "/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/label"
    prior_dir = "/public/home/lingshan/HECKTOR2025/halfbody_resampled_cropped/prior"
    
    # 生成先验图
    create_prior_map(labels_dir, prior_dir, sigma=10) 

