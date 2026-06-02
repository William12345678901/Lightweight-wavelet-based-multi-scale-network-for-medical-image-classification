import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse
from train import train_model, get_dataset, get_dataloader, evaluate_model
import os
from ours import MedDecompNet
import json
from datetime import datetime
import pandas as pd
import torchvision.transforms as transforms
import numpy as np

class SimplifiedConv(nn.Module):
    """替代DynamicDepthwiseConv的普通卷积模块"""
    def __init__(self, in_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size, 
                            padding=kernel_size//2, groups=in_channels)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class NoWaveletBlock(nn.Module):
    """移除小波变换的Block"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            SimplifiedConv(in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            SimplifiedConv(in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.shortcut = nn.Conv2d(in_channels, in_channels, 1)
    
    def forward(self, x):
        identity = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x + identity

class NoWaveletNoDynamicBlock(nn.Module):
    """移除小波变换和动态卷积的Block"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            SimplifiedConv(in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            SimplifiedConv(in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.shortcut = nn.Conv2d(in_channels, in_channels, 1)
    
    def forward(self, x):
        identity = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x + identity

class NoDynamicBlock(nn.Module):
    """移除动态卷积的Block"""
    def __init__(self, in_channels):
        super().__init__()
        self.dwt = DWTForward(J=1, wave='haar')
        self.idwt = DWTInverse(wave='haar')
        self.conv_low = nn.Sequential(
            SimplifiedConv(in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.conv_high = nn.ModuleList([
            nn.Sequential(
                SimplifiedConv(in_channels),
                nn.BatchNorm2d(in_channels),
                nn.ReLU()
            ) for _ in range(3)
        ])
        self.shortcut = nn.Conv2d(in_channels, in_channels, 1)
    
    def forward(self, x):
        identity = self.shortcut(x)
        yl, yh = self.dwt(x)
        yl = self.conv_low(yl)
        high_features = []
        for i in range(3):
            h = self.conv_high[i](yh[0][:,:,i,:,:])
            high_features.append(h)
        high_stack = torch.stack(high_features, dim=2)
        x = self.idwt((yl, [high_stack]))
        return x + identity

def save_results_to_csv(results, csv_path):
    """将实验结果保存为CSV文件
    
    Args:
        results: 实验结果字典
        csv_path: CSV文件保存路径
    """
    # 准备数据列表
    data = []
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    for exp_name, exp_results in results.items():
        # 获取每个数据集的最佳指标
        train_metrics = exp_results['best_train_metrics']
        val_metrics = exp_results['best_metrics']
        test_metrics = exp_results['test_metrics']
        
        # 创建一行数据
        row = {'experiment': exp_name}
        
        # 添加训练集指标
        for metric in metrics:
            row[f'train_{metric}'] = train_metrics[metric]
        
        # 添加验证集指标
        for metric in metrics:
            row[f'val_{metric}'] = val_metrics[metric]
        
        # 添加测试集指标
        for metric in metrics:
            row[f'test_{metric}'] = test_metrics[metric]
        
        data.append(row)
    
    # 创建DataFrame并保存为CSV
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

def create_ablation_model(block_class):
    """创建使用指定Block类的模型变体"""
    class AblationModel(nn.Module):
        def __init__(self, num_classes=2, in_channels=3):
            super().__init__()
            self.init_conv = nn.Sequential(
                nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU()
            )
            self.block1 = block_class(16)
            self.pool1 = nn.MaxPool2d(2)
            self.block2 = block_class(16)
            self.channel_expand = nn.Conv2d(16, 32, 1)
            self.block3 = block_class(32)
            self.global_pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(
                nn.Linear(32, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes)
            )
        
        def forward(self, x):
            x = self.init_conv(x)
            x = self.block1(x)
            x = self.pool1(x)
            identity = x
            x = self.block2(x)
            x = x + identity
            x = self.channel_expand(x)
            x = self.block3(x)
            x = self.global_pool(x)
            x = x.view(x.size(0), -1)
            return self.classifier(x)
    
    return AblationModel

def convert_to_serializable(obj):
    """Convert numpy arrays and other non-serializable objects to native Python types."""
    import numpy as np
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
        np.int16, np.int32, np.int64, np.uint8,
        np.uint16, np.uint32, np.uint64)):
        return int(obj)
    elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.bool_)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    return obj

def run_ablation_experiments(save_dir='ablation_results', num_epochs=50, batch_size=32):
    """在三个医学图像数据集上运行所有消融实验
    
    Args:
        save_dir: 保存目录
        num_epochs: 训练轮数
        batch_size: 批次大小
    """
    # 设置随机种子
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 数据集名称
    dataset_names = [
        'Covid-19 Image Dataset',
        'Brain Tumor Classification MRI Images',
        'Breast Ultrasound Images Dataset'
    ]
    
    # 实验配置
    experiments = {
        'full_model': lambda num_classes: MedDecompNet(num_classes=num_classes),  # 完整模型
        'no_wavelet': lambda num_classes: create_ablation_model(NoWaveletBlock)(num_classes=num_classes),  # 移除小波变换
        'no_dynamic': lambda num_classes: create_ablation_model(NoDynamicBlock)(num_classes=num_classes),  # 移除动态卷积
        'no_wavelet_no_dynamic': lambda num_classes: create_ablation_model(NoWaveletNoDynamicBlock)(num_classes=num_classes)  # 移除两者
    }
    
    # 创建保存目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = os.path.join(save_dir, timestamp)
    os.makedirs(save_dir, exist_ok=True)
    
    # 数据转换
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                          std=[0.229, 0.224, 0.225])
    ])
    
    all_results = {}
    data_dir = './datasets'  # 数据集根目录
    
    # 遍历每个数据集
    for dataset_name in dataset_names:
        print(f"\nProcessing dataset: {dataset_name}")
        
        # 获取数据集实例以确定类别数量
        train_dataset = get_dataset(data_dir, dataset_name, 'train')
        num_classes = len(train_dataset.classes)
        print(f"Number of classes in {dataset_name}: {num_classes}")
        
        # 获取数据加载器
        train_loader = get_dataloader(data_dir, dataset_name, batch_size, 'train', transform)
        val_loader = get_dataloader(data_dir, dataset_name, batch_size, 'val', transform)
        test_loader = get_dataloader(data_dir, dataset_name, batch_size, 'test', transform)
        
        dataset_results = {}
        
        # 对每个数据集运行所有实验
        for exp_name, model_fn in experiments.items():
            print(f"\nRunning experiment: {exp_name}")
            
            # 初始化模型和训练组件
            model = model_fn(num_classes=num_classes).to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=0.1, patience=5, verbose=True
            )
            
            # 记录每个epoch的结果
            history = {
                'train_loss': [], 'val_loss': [], 'test_loss': [],
                'train_metrics': [], 'val_metrics': [], 'test_metrics': [],
                'learning_rates': []
            }
            
            best_val_acc = float('-inf')
            best_model_state = None
            best_epoch_metrics = None
            
            # 训练循环
            for epoch in range(num_epochs):
                print(f"\nEpoch {epoch+1}/{num_epochs}")
                model.train()
                
                # 训练阶段
                train_loss = 0
                for batch_idx, (data, labels) in enumerate(train_loader):
                    data, labels = data.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = model(data)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()
                
                # 在所有数据集上评估
                model.eval()
                train_metrics, train_loss, _ = evaluate_model(model, train_loader, criterion, device)
                val_metrics, val_loss, _ = evaluate_model(model, val_loader, criterion, device)
                test_metrics, test_loss, _ = evaluate_model(model, test_loader, criterion, device)
                
                # 更新学习率
                scheduler.step(val_metrics['accuracy'])
                
                # 保存当前epoch的结果
                history['train_loss'].append(train_loss)
                history['val_loss'].append(val_loss)
                history['test_loss'].append(test_loss)
                history['train_metrics'].append(train_metrics)
                history['val_metrics'].append(val_metrics)
                history['test_metrics'].append(test_metrics)
                history['learning_rates'].append(optimizer.param_groups[0]['lr'])
                
                # 打印当前epoch的结果
                print(f"Train Acc: {train_metrics['accuracy']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}, Test Acc: {test_metrics['accuracy']:.4f}")
                
                # 保存最佳模型
                if val_metrics['accuracy'] > best_val_acc:
                    best_val_acc = val_metrics['accuracy']
                    best_model_state = model.state_dict()
                    best_epoch_metrics = {
                        'train': train_metrics,
                        'val': val_metrics,
                        'test': test_metrics,
                        'epoch': epoch + 1
                    }
            
            # 保存实验结果
            dataset_results[exp_name] = {
                'best_train_metrics': best_epoch_metrics['train'],
                'best_metrics': best_epoch_metrics['val'],
                'test_metrics': best_epoch_metrics['test'],
                'best_epoch': best_epoch_metrics['epoch'],
                'history': history
            }
            
            # 保存最佳模型
            model_save_dir = os.path.join(save_dir, dataset_name)
            os.makedirs(model_save_dir, exist_ok=True)
            torch.save(best_model_state, os.path.join(model_save_dir, f'{exp_name}_best.pth'))
        
        all_results[dataset_name] = dataset_results
    
    # 保存所有结果
    with open(os.path.join(save_dir, 'all_ablation_results.json'), 'w') as f:
        json.dump(convert_to_serializable(all_results), f, indent=4)
    
    # 为每个数据集创建单独的CSV文件
    for dataset_name, dataset_results in all_results.items():
        csv_path = os.path.join(save_dir, f'{dataset_name}_results.csv')
        save_results_to_csv(dataset_results, csv_path)
    
    return all_results

if __name__ == '__main__':
    results = run_ablation_experiments()
    print("\nAblation experiments completed. Results saved in ablation_results directory.")