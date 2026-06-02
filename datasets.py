import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split

class BaseDataset(Dataset):
    def __init__(self, transform=None):
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform
            
    def _convert_to_rgb(self, image):
        if image.mode == 'L':
            return Image.merge('RGB', (image, image, image))
        elif image.mode == 'RGBA':
            return image.convert('RGB')
        return image

class UnifiedDataset(BaseDataset):
    """统一格式的数据集类
    数据集结构：
    datasets/
        dataset1/
            - class1/
                - image1.jpg
            - class2/
                - image2.jpg
        dataset2/
            - class1/
                - image3.jpg
            - class2/
                - image4.jpg
    """
    def __init__(self, data_dir, dataset_name, transform=None, split='train', val_split=0.2):
        super().__init__(transform)
        
        self.data_dir = os.path.join(data_dir, dataset_name)
        print(f"Loading dataset {dataset_name} from: {self.data_dir}")
        
        # 检查目录是否存在
        if not os.path.exists(self.data_dir):
            raise ValueError(f"Dataset directory not found: {self.data_dir}")
        
        # 获取所有类别（文件夹名称）
        self.classes = [cls for cls in sorted(os.listdir(self.data_dir)) 
                       if not cls.startswith('.') and os.path.isdir(os.path.join(self.data_dir, cls))]
        print(f"Found classes in {dataset_name}: {self.classes}")
        
        if not self.classes:
            raise ValueError(f"No valid class directories found in {self.data_dir}")
            
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # 收集所有数据
        all_data = []
        for cls in self.classes:
            cls_dir = os.path.join(self.data_dir, cls)
            class_files = [f for f in os.listdir(cls_dir) 
                         if not f.startswith('.') and f.endswith(('.png', '.jpg', '.jpeg'))]
            print(f"Found {len(class_files)} images in class {cls}")
            
            for img_name in class_files:
                all_data.append((os.path.join(cls_dir, img_name), self.class_to_idx[cls]))
        
        if not all_data:
            raise ValueError(f"No valid images found in {self.data_dir}")
            
        print(f"Total number of images in {dataset_name}: {len(all_data)}")
        
        # 划分训练集和验证集
        train_data, val_data = train_test_split(
            all_data,
            test_size=val_split,
            random_state=42,
            stratify=[x[1] for x in all_data]
        )
        
        # 根据split参数选择对应的数据集
        self.data = train_data if split == 'train' else val_data
        
        # 打印数据集统计信息
        print(f"Number of {split} samples in {dataset_name}: {len(self.data)}")
        print(f"Class distribution in {dataset_name} {split} set:")
        labels = [x[1] for x in self.data]
        unique, counts = np.unique(labels, return_counts=True)
        for label, count in zip(unique, counts):
            print(f"  Class {label}: {count} samples ({self.classes[label]})")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path)
        image = self._convert_to_rgb(image)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_dataset(data_dir, dataset_name, split='train', transform=None):
    """
    统一的数据集获取接口
    
    Args:
        data_dir: 数据集根目录
        dataset_name: 数据集名称
        split: 'train' 或 'val'
        transform: 可选的数据转换
    
    Returns:
        dataset: 数据集实例
    """
    return UnifiedDataset(data_dir, dataset_name, transform=transform, split=split)

def get_balanced_sampler(dataset):
    """创建一个平衡的采样器，确保每个类别的样本被均匀采样
    
    Args:
        dataset: UnifiedDataset对象
        
    Returns:
        WeightedRandomSampler 对象
    """
    labels = [x[1] for x in dataset.data]
    
    # 确保标签是整数类型的numpy数组
    labels = np.array(labels, dtype=np.int64)
    
    # 计算类别权重
    class_counts = np.bincount(labels)
    class_weights = 1. / np.maximum(class_counts, 1)
    weights = class_weights[labels]
    
    # 创建采样器
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights).float(),
        num_samples=len(dataset),
        replacement=True
    )
    return sampler

def get_dataloader(data_dir, dataset_name, batch_size, split='train', transform=None, num_workers=4, balanced=True):
    """
    获取数据加载器
    
    Args:
        data_dir: 数据目录
        dataset_name: 数据集名称
        batch_size: 批次大小
        split: 'train' 或 'val'
        transform: 数据转换
        num_workers: 数据加载的工作进程数
        balanced: 是否使用平衡采样（仅在训练集中使用）
        
    Returns:
        数据加载器
    """
    dataset = get_dataset(data_dir, dataset_name, split, transform)
    
    # 只在训练集使用平衡采样
    if balanced and split == 'train':
        sampler = get_balanced_sampler(dataset)
        shuffle = False  # 使用sampler时，shuffle必须为False
    else:
        sampler = None
        shuffle = (split == 'train')  # 只在训练集打乱数据
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        sampler=sampler
    )