import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from datasets import get_dataset, get_dataloader
from baseline_models import (
    ResNet, ViT, EfficientNet, MaxViT, BasicBlock,
    ShuffleNetV2, RegNet, SwinTransformer
)
from ours import MedDecompNet
import os
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score, confusion_matrix
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime
import torchvision.transforms as transforms

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_acc = None
        self.early_stop = False
        
    def __call__(self, val_acc):
        if self.best_acc is None:
            self.best_acc = val_acc
        elif val_acc < self.best_acc + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_acc = val_acc
            self.counter = 0

def compute_metrics(all_labels, all_probs, all_preds):
    """计算各项指标
    
    Args:
        all_labels: 真实标签
        all_probs: 预测概率 (N, num_classes)
        all_preds: 预测类别
        
    Returns:
        包含各项指标的字典
    """
    metrics = {}
    
    # 计算准确率
    metrics['accuracy'] = accuracy_score(all_labels, all_preds)
    
    # 计算AUC
    unique_labels = np.unique(all_labels)
    num_classes = len(unique_labels)
    
    if num_classes > 1:
        if num_classes == 2:
            # 二分类问题
            try:
                metrics['auc'] = roc_auc_score(all_labels, all_probs[:, 1])
            except Exception:
                metrics['auc'] = float('nan')
        else:
            # 多分类问题
            try:
                # 确保预测概率的类别数量正确
                if all_probs.shape[1] == num_classes:
                    metrics['auc'] = roc_auc_score(all_labels, all_probs, multi_class='ovr')
                else:
                    metrics['auc'] = float('nan')
            except Exception:
                metrics['auc'] = float('nan')
    else:
        metrics['auc'] = float('nan')
    
    # 计算precision, recall, f1
    metrics['precision'] = precision_score(all_labels, all_preds, 
                                        average='macro', 
                                        zero_division=0)
    metrics['recall'] = recall_score(all_labels, all_preds, 
                                   average='macro', 
                                   zero_division=0)
    metrics['f1'] = f1_score(all_labels, all_preds, 
                            average='macro', 
                            zero_division=0)
    
    # 添加类别分布信息
    class_counts = np.bincount(all_labels)
    metrics['class_distribution'] = class_counts.tolist()
    
    return metrics

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()

def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)  # [batch_size, num_classes]
            
            # 确保输出和标签的维度匹配
            if len(outputs.shape) > 2:  # 如果输出是 [batch_size, channels, height, width]
                outputs = outputs.view(outputs.size(0), -1)  # 展平为 [batch_size, channels*height*width]
            
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            probs = torch.softmax(outputs, dim=1).detach()
            _, preds = outputs.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    metrics = compute_metrics(all_labels, all_probs, all_preds)
    return val_loss / len(val_loader), metrics, all_labels, all_preds

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, 
                device, num_epochs, save_dir, dataset_name, model_name):
    """训练模型
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        criterion: 损失函数
        optimizer: 优化器
        scheduler: 学习率调度器
        device: 设备
        num_epochs: 训练轮数
        save_dir: 保存目录
        dataset_name: 数据集名称
        model_name: 模型名称
    
    Returns:
        history: 训练历史
        best_metrics: 最优epoch的评估指标
    """
    model = model.to(device)
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_metrics': [],
        'val_metrics': [],
        'learning_rates': []
    }
    
    # 记录最佳模型和指标
    best_val_acc = float('-inf')
    best_model_path = os.path.join(save_dir, f'best_{model_name}.pth')
    best_metrics = None
    early_stopping = EarlyStopping(patience=10)
    
    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        
        # 训练阶段
        model.train()
        train_loss = 0
        all_labels = []
        all_preds = []
        all_probs = []
        
        for batch_idx, (data, labels) in enumerate(tqdm(train_loader, desc='Training')):
            data, labels = data.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(data)
            
            # 确保输出和标签的维度匹配
            if len(outputs.shape) > 2:  # 如果输出是 [batch_size, channels, height, width]
                outputs = outputs.view(outputs.size(0), -1)  # 展平为 [batch_size, channels*height*width]
            
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # 记录预测结果
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.detach().cpu().numpy())
        
        train_loss /= len(train_loader)
        
        # 计算训练指标
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        train_metrics = compute_metrics(all_labels, all_probs, all_preds)
        
        # 验证阶段
        val_loss, val_metrics, val_labels, val_preds = validate(model, val_loader, criterion, device)
        
        # 更新学习率调度器，使用验证准确率作为指标
        scheduler.step(val_metrics["accuracy"])
        current_lr = optimizer.param_groups[0]['lr']
        
        # 保存历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_metrics'].append(train_metrics)
        history['val_metrics'].append(val_metrics)
        history['learning_rates'].append(current_lr)
        
        # 打印当前epoch的结果
        print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        print(f'Train Acc: {train_metrics["accuracy"]:.4f}, Val Acc: {val_metrics["accuracy"]:.4f}')
        print(f'Learning Rate: {current_lr}')
        
        # 保存最佳模型和指标
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_metrics = val_metrics
            torch.save(model.state_dict(), best_model_path)
            
            # 保存混淆矩阵
            cm_path = os.path.join(save_dir, f'confusion_matrix_{model_name}.png')
            plot_confusion_matrix(val_labels, val_preds, cm_path)
        
        # 早停检查
        early_stopping(val_metrics["accuracy"])
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break
    
    return history, best_metrics

def evaluate_model(model, test_loader, criterion, device):
    """在测试集上评估模型
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        criterion: 损失函数
        device: 设备
    
    Returns:
        test_metrics: 测试集上的评估指标
    """
    model.eval()
    test_loss = 0
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for data, labels in tqdm(test_loader, desc='Testing'):
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            
            # 记录预测结果
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.detach().cpu().numpy())
    
    test_loss /= len(test_loader)
    
    # 计算测试指标
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    test_metrics = compute_metrics(all_labels, all_probs, all_preds)
    
    # 保存混淆矩阵
    return test_metrics, all_labels, all_preds

def save_history(history, save_path):
    with open(save_path, 'w') as f:
        json.dump(history, f, indent=4)

def get_model(model_name, num_classes, in_channels=3):
    """获取指定的模型
    
    Args:
        model_name: 模型名称
        num_classes: 类别数量
        in_channels: 输入通道数
    
    Returns:
        model: 模型实例
    """
    model_dict = {
        'resnet': lambda: ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, in_channels=in_channels),
        'vit': lambda: ViT(num_classes=num_classes, in_channels=in_channels),
        'efficientnet': lambda: EfficientNet(num_classes=num_classes, in_channels=in_channels),
        'mobilevit': lambda: MobileViTv2(num_classes=num_classes, in_channels=in_channels),
        'maxvit': lambda: MaxViT(num_classes=num_classes, in_channels=in_channels),
        'vgg16': lambda: VGG16(num_classes=num_classes, in_channels=in_channels),
        'densenet': lambda: DenseNet(num_classes=num_classes, in_channels=in_channels),
        'shufflenet': lambda: ShuffleNetV2(num_classes=num_classes, in_channels=in_channels),
        'squeezenet': lambda: SqueezeNet(num_classes=num_classes, in_channels=in_channels),
        'unet': lambda: UNet(num_classes=num_classes, in_channels=in_channels),
        'meddecompnet': lambda: MedDecompNet(num_classes=num_classes, in_channels=in_channels),
        'mlpmixer': lambda: MLPMixer(num_classes=num_classes, in_channels=in_channels),
        'regnet': lambda: RegNet(num_classes=num_classes, in_channels=in_channels),
        'swin': lambda: SwinTransformer(num_classes=num_classes, in_channels=in_channels)
    }
    
    if model_name not in model_dict:
        raise ValueError(f'不支持的模型: {model_name}')
    
    return model_dict[model_name]()

def main():
    # 设置随机种子
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 获取数据集名称和模型名称
    dataset_names = ['Covid-19 Image Dataset', 'Brain Tumor Classification MRI Images', 'Breast Ultrasound Images Dataset']  
    model_names = ['resnet', 'vit', 'efficientnet', 'maxvit', 'shufflenet', 'regnet', 'swin']
    
    # 训练参数
    num_epochs = 20
    batch_size = 32
    learning_rate = 0.001
    
    # 数据集配置
    data_dir = './datasets'  
    
    # 数据转换
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                          std=[0.229, 0.224, 0.225])
    ])
    
    # 创建结果目录
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)
    
    # 创建CSV文件来保存所有结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(results_dir, f'model_evaluation_{timestamp}.csv')
    
    # 写入CSV头部
    with open(csv_path, 'w') as f:
        f.write('Dataset,Model,Val_Accuracy,Val_AUC,Val_Precision,Val_Recall,Val_F1\n')
    
    # 遍历每个数据集
    for dataset_name in dataset_names:
        print(f"\nProcessing dataset: {dataset_name}")
        
        # 获取数据加载器
        train_loader = get_dataloader(data_dir, dataset_name, batch_size, 'train', transform)
        val_loader = get_dataloader(data_dir, dataset_name, batch_size, 'val', transform)
        
        # 获取类别数量
        dataset = get_dataset(data_dir, dataset_name, 'train')
        num_classes = len(dataset.classes)
        print(f"Number of classes in {dataset_name}: {num_classes}")
        
        # 遍历每个模型进行训练和评估
        for model_name in model_names:
            print(f'\nTraining {model_name} on {dataset_name}')
            
            # 创建模型
            model = get_model(model_name, num_classes).to(device)
            
            # 损失函数和优化器
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=5, verbose=True)
            
            # 创建模型保存目录
            model_dir = os.path.join(results_dir, dataset_name, model_name)
            os.makedirs(model_dir, exist_ok=True)
            
            # 训练模型
            history, best_metrics = train_model(
                model, train_loader, val_loader, criterion, optimizer, scheduler,
                device, num_epochs, model_dir, dataset_name, model_name
            )
            
            # 保存训练历史
            save_history(history, os.path.join(model_dir, 'history.json'))
            
            # 加载最佳模型
            best_model_path = os.path.join(model_dir, f'best_{model_name}.pth')
            model.load_state_dict(torch.load(best_model_path))
            
            # 在验证集上评估最佳模型
            val_metrics, val_labels, val_preds = evaluate_model(model, val_loader, criterion, device)
            
            # 保存验证集的混淆矩阵
            cm_path = os.path.join(model_dir, f'val_confusion_matrix_{model_name}.png')
            plot_confusion_matrix(val_labels, val_preds, cm_path)
            
            # 将验证集结果写入CSV文件
            with open(csv_path, 'a') as f:
                f.write(f"{dataset_name},{model_name},{val_metrics['accuracy']:.4f},"
                       f"{val_metrics['auc']:.4f},{val_metrics['precision']:.4f},"
                       f"{val_metrics['recall']:.4f},{val_metrics['f1']:.4f}\n")
            
            # 释放GPU内存
            del model
            torch.cuda.empty_cache()
    
    print(f'\nAll results have been saved to {csv_path}')

if __name__ == '__main__':
    main()
