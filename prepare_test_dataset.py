import os
import shutil
from pathlib import Path
import argparse

def prepare_test_data(ct_dir: Path, output_dir: Path, use_symlink: bool = True):
    """准备测试数据，转换为nnUNet期望的格式"""
    print(f"准备测试数据...")
    print(f"CT目录: {ct_dir}")
    print(f"输出目录: {output_dir}")
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取所有CT文件
    ct_files = sorted([f for f in ct_dir.glob('*.nii*') if f.is_file()])
    print(f"找到 {len(ct_files)} 个CT文件")
    
    for ct_file in ct_files:
        # 从 CHUM-001__CT.nii.gz 格式提取病人ID
        patient_id = ct_file.name.split('__')[0]
        
        # 创建nnUNet格式的文件名：PID_0000.nii.gz
        dest_name = f"{patient_id}_0000.nii.gz"
        dest_path = output_dir / dest_name
        
        print(f"处理: {ct_file.name} -> {dest_name}")
        
        # 复制或创建符号链接
        if use_symlink:
            if dest_path.exists():
                dest_path.unlink()
            dest_path.symlink_to(ct_file.absolute())
        else:
            shutil.copy(ct_file, dest_path)
    
    print("数据准备完成！")
    print(f"总共处理了 {len(ct_files)} 个文件")

def main():
    parser = argparse.ArgumentParser(description="准备nnUNet测试数据")
    parser.add_argument('--ct_dir', type=Path, required=True,
                      help='包含测试CT图像的目录')
    parser.add_argument('--output_dir', type=Path, required=True,
                      help='输出目录，用于存放处理后的测试数据')
    parser.add_argument('--use_symlink', action='store_true',
                      help='使用符号链接代替复制文件以节省空间')
    
    args = parser.parse_args()
    prepare_test_data(args.ct_dir, args.output_dir, args.use_symlink)

if __name__ == '__main__':
    main() 