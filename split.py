import os
import pickle
from pathlib import Path

# 定义路径
base_dir = Path("datasets/Brain Tumor Classification MRI Images")
images_dir = base_dir / "bt_images"
labels_path = base_dir / "labels.pickle"

def load_labels():
    """加载标签数据"""
    with open(labels_path, 'rb') as f:
        return pickle.load(f)

def create_category_dirs(labels):
    """为每个类别创建目录"""
    # 获取唯一的类别
    categories = set(labels)
    for category in categories:
        category_dir = base_dir / str(category)
        category_dir.mkdir(exist_ok=True)
        print(f"Created directory for category: {category}")
    return categories

def organize_images(labels):
    """将图片移动到对应的类别目录"""
    for i, label in enumerate(labels):
        # 图片文件名是从1开始的
        img_name = f"{i+1}.jpg"
        src_path = images_dir / img_name
        if not src_path.exists():
            print(f"Warning: Source image not found: {img_name}")
            continue
            
        dst_path = base_dir / str(label) / img_name
        # 使用 copy2 来保留文件的元数据
        import shutil
        shutil.copy2(src_path, dst_path)
        print(f"Copied {img_name} to category {label} folder")

def main():
    # 加载标签
    print("Loading labels...")
    labels = load_labels()
    print(f"Loaded {len(labels)} labels")
    
    # 创建类别目录
    print("\nCreating category directories...")
    categories = create_category_dirs(labels)
    print(f"Found categories: {categories}")
    
    # 整理图片
    print("\nOrganizing images...")
    organize_images(labels)
    
    print("\nDone! Images have been organized into their respective category folders.")

if __name__ == "__main__":
    main()