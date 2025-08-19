import os
import glob
import nibabel as nib
import numpy as np
from pathlib import Path

def convert_labels(input_dir):
    """将标签2（GTVn）转换为标签0（背景），只保留标签1（GTVp）"""
    label_files = glob.glob(os.path.join(input_dir, "*.nii.gz"))
    print(f"找到 {len(label_files)} 个标签文件")
    
    for label_file in label_files:
        print(f"处理: {os.path.basename(label_file)}")
        
        # 读取标签文件
        img = nib.load(label_file)
        data = img.get_fdata()
        
        # 检查是否包含标签2
        if 2 in np.unique(data):
            print(f"  - 发现标签2，转换为背景")
            # 将标签2转换为0（背景）
            data[data == 2] = 0
            
            # 保存修改后的文件
            new_img = nib.Nifti1Image(data, img.affine, img.header)
            nib.save(new_img, label_file)
            print(f"  - 已保存修改后的文件")
        else:
            print(f"  - 未发现标签2，跳过")

if __name__ == "__main__":
    label_dir = "/public/home/lingshan/HECKTOR2025/NNUNET_729/nnUNet_raw/Dataset729_HECKTOR_GTVp/labelsTr"
    print(f"开始处理标签文件...")
    convert_labels(label_dir)
    print("处理完成！") 