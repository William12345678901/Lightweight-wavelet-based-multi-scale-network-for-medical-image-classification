import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from train import train_model
from datasets import get_dataset, get_dataloader
import itertools
import json
from datetime import datetime
import os
import torchvision.transforms as transforms
import numpy as np
from pytorch_wavelets import DWTForward, DWTInverse
import torch.nn.functional as F

class DynamicDepthwiseConv(nn.Module):
    def __init__(self, in_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_params = nn.Sequential(
            nn.Conv2d(in_channels, 16, 1),
            nn.ReLU(),
            nn.Conv2d(16, in_channels * kernel_size**2, 1)
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
        kernel_params = self.conv_params(x)
        kernel_params = kernel_params.view(B, C, self.kernel_size**2, H, W)
        x_unfold = F.unfold(x, self.kernel_size, padding=self.kernel_size//2)
        x_unfold = x_unfold.view(B, C, self.kernel_size**2, H, W)
        out = (x_unfold * kernel_params).sum(dim=2)
        return out

class WaveletBlock(nn.Module):
    def __init__(self, in_channels, wavelet_level, kernel_size):
        super().__init__()
        self.dwt = DWTForward(J=wavelet_level, wave='haar')
        self.idwt = DWTInverse(wave='haar')
        self.conv_low = nn.Sequential(
            DynamicDepthwiseConv(in_channels, kernel_size),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.conv_high = nn.ModuleList([
            nn.Sequential(
                DynamicDepthwiseConv(in_channels, kernel_size),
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

class MedDecompNet(nn.Module):
    def __init__(self, num_classes=2, kernel_size=3, wavelet_level=1, initial_channels=16):
        super().__init__()
        # 使用initial_channels作为初始特征通道数
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, initial_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(initial_channels),
            nn.ReLU()
        )
        
        # 第一个WaveletBlock和池化
        self.block1 = WaveletBlock(initial_channels, wavelet_level, kernel_size)
        self.pool1 = nn.MaxPool2d(2)
        
        # 第二个WaveletBlock
        self.block2 = WaveletBlock(initial_channels, wavelet_level, kernel_size)
        
        # 通道扩增和第三个WaveletBlock
        expanded_channels = initial_channels * 2
        self.channel_expand = nn.Conv2d(initial_channels, expanded_channels, 1)
        self.block3 = WaveletBlock(expanded_channels, wavelet_level, kernel_size)
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(expanded_channels, expanded_channels * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(expanded_channels * 2, num_classes)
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

def grid_search():
    # 设置随机种子
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    
    # 定义要搜索的超参数网格
    param_grid = {
        'kernel_size': [1, 3, 5, 7, 9],  # 动态深度卷积的核大小
        'initial_channels': [16, 32, 64, 128, 256]  # 初始特征通道数
    }
    
    # 创建保存结果的目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = f'sensitivity_results_{timestamp}'
    os.makedirs(results_dir, exist_ok=True)
    
    # 数据集配置
    data_dir = './datasets'
    dataset_names = [
        'Covid-19 Image Dataset',
        'Brain Tumor Classification MRI Images',
        'Breast Ultrasound Images Dataset'
    ]
    
    # 数据转换
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                          std=[0.229, 0.224, 0.225])
    ])
    
    # 固定的训练参数
    batch_size = 32  # 减小batch_size
    learning_rate = 0.001
    num_epochs = 100
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 设置CUDA内存分配器
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        import gc
        gc.collect()
    
    # 创建CSV文件来保存所有结果
    csv_path = os.path.join(results_dir, 'sensitivity_results.csv')
    with open(csv_path, 'w') as f:
        f.write('Dataset,Kernel_Size,Initial_Channels,Val_Accuracy,Val_AUC,Val_Precision,Val_Recall,Val_F1\n')
    
    try:
        # 对每个数据集进行实验
        for dataset_name in dataset_names:
            print(f"\n开始在数据集 {dataset_name} 上进行实验")
            
            # 为每个数据集创建单独的结果目录
            dataset_results_dir = os.path.join(results_dir, dataset_name)
            os.makedirs(dataset_results_dir, exist_ok=True)
            
            # 获取数据加载器
            train_loader = get_dataloader(data_dir, dataset_name, batch_size, 'train', transform)
            val_loader = get_dataloader(data_dir, dataset_name, batch_size, 'val', transform)
            
            # 获取类别数量
            dataset = get_dataset(data_dir, dataset_name, 'train')
            num_classes = len(dataset.classes)
            print(f"Number of classes in {dataset_name}: {num_classes}")
            
            # 记录该数据集的所有结果
            dataset_results = []
            
            # 对每个超参数组合进行训练和评估
            for params in itertools.product(*param_grid.values()):
                param_dict = dict(zip(param_grid.keys(), params))
                print(f"\n正在测试参数组合: {param_dict}")
                
                try:
                    # 清理GPU内存
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                        gc.collect()
                    
                    # 初始化模型
                    model = MedDecompNet(
                        num_classes=num_classes,
                        kernel_size=param_dict['kernel_size'],
                        wavelet_level=1,  # 固定为1
                        initial_channels=param_dict['initial_channels']
                    )
                    model = model.to(device)
                    
                    # 设置损失函数和优化器
                    criterion = nn.CrossEntropyLoss()
                    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
                    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=5)
                    
                    # 训练模型
                    save_dir = os.path.join(dataset_results_dir, 
                                          f"k{param_dict['kernel_size']}_c{param_dict['initial_channels']}")
                    os.makedirs(save_dir, exist_ok=True)
                    
                    history, best_metrics = train_model(
                        model=model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        criterion=criterion,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        device=device,
                        num_epochs=num_epochs,
                        save_dir=save_dir,
                        dataset_name=dataset_name,
                        model_name='MedDecompNet'
                    )
                    
                    # 记录结果
                    result = {
                        'params': param_dict,
                        'best_metrics': best_metrics,
                        'final_metrics': history['val_metrics'][-1] if history['val_metrics'] else None
                    }
                    dataset_results.append(result)
                    
                    # 保存当前组合的结果
                    with open(os.path.join(save_dir, 'results.json'), 'w') as f:
                        json.dump(result, f, indent=4)
                    
                    # 将结果写入CSV
                    if result['final_metrics']:
                        with open(csv_path, 'a') as f:
                            f.write(f"{dataset_name},{param_dict['kernel_size']},"
                                   f"{param_dict['initial_channels']},{result['final_metrics']['accuracy']:.4f},"
                                   f"{result['final_metrics']['auc']:.4f},{result['final_metrics']['precision']:.4f},"
                                   f"{result['final_metrics']['recall']:.4f},{result['final_metrics']['f1']:.4f}\n")
                    
                    # 清理内存
                    del model, criterion, optimizer, scheduler
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                        gc.collect()
                
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"GPU内存不足，跳过当前参数组合: {param_dict}")
                        if device.type == 'cuda':
                            torch.cuda.empty_cache()
                            gc.collect()
                        continue
                    else:
                        raise e
            
            # 保存该数据集的所有结果
            with open(os.path.join(dataset_results_dir, 'all_results.json'), 'w') as f:
                json.dump(dataset_results, f, indent=4)
            
            # 找出该数据集的最佳参数组合
            if dataset_results:
                best_result = max(dataset_results, key=lambda x: x['best_metrics']['accuracy'])
                print(f"\n数据集 {dataset_name} 的最佳参数组合:")
                print(json.dumps(best_result, indent=4))
            else:
                print(f"\n数据集 {dataset_name} 没有成功的实验结果")
    
    except Exception as e:
        print(f"发生错误: {str(e)}")
        raise e
    finally:
        # 最后清理一次内存
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            gc.collect()
    
    print(f"\n所有实验完成！结果保存在: {results_dir}")

if __name__ == '__main__':
    grid_search()