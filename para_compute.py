import torch
import torch.nn as nn
from baseline_models import (
    ViT, EfficientNet, MaxViT, BasicBlock,
    ShuffleNetV2, RegNet, SwinTransformer
)
from ours import MedDecompNet
import os
import pandas as pd
from collections import OrderedDict

def count_parameters(model):
    """计算模型的参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }

def format_params_count(count):
    """格式化参数数量，转换为更易读的形式"""
    def format_number(num):
        if num >= 1e9:
            return f"{num/1e9:.2f}B"
        elif num >= 1e6:
            return f"{num/1e6:.2f}M"
        elif num >= 1e3:
            return f"{num/1e3:.2f}K"
        return str(num)
    
    return {k: format_number(v) for k, v in count.items()}

def load_model_from_checkpoint(model, checkpoint_path):
    """从检查点加载模型"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(checkpoint, OrderedDict):
        model.load_state_dict(checkpoint)
    elif 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    return model

def main():
    # 数据集和对应的类别数
    datasets_config = {
        'Brain Tumor Classification MRI Images': {'num_classes': 4},
        'Breast Ultrasound Images Dataset': {'num_classes': 3},
        'Covid-19 Image Dataset': {'num_classes': 3}
    }
    
    # 模型配置
    models_config = {
        'vit': {
            'class': ViT,
            'args': {'in_channels': 3},
            'checkpoint_dir': 'vit'
        },
        'maxvit': {
            'class': MaxViT,
            'args': {'in_channels': 3},
            'checkpoint_dir': 'maxvit'
        },
        'shufflenet': {
            'class': ShuffleNetV2,
            'args': {'in_channels': 3},
            'checkpoint_dir': 'shufflenet'
        },
        'regnet': {
            'class': RegNet,
            'args': {'in_channels': 3},
            'checkpoint_dir': 'regnet'
        },
        'swin': {
            'class': SwinTransformer,
            'args': {'in_channels': 3},
            'checkpoint_dir': 'swin'
        }
    }
    
    # 存储结果
    results = []
    
    # 遍历所有数据集
    for dataset_name, dataset_config in datasets_config.items():
        print(f"\n处理数据集: {dataset_name}")
        base_path = f"results/{dataset_name}"
        
        # 遍历所有模型
        for model_name, model_config in models_config.items():
            print(f"处理模型: {model_name}")
            
            # 添加num_classes到模型参数
            model_args = model_config['args'].copy()
            model_args['num_classes'] = dataset_config['num_classes']
            
            # 创建模型实例
            try:
                model = model_config['class'](**model_args)
                
                # 尝试加载检查点
                checkpoint_dir = model_config['checkpoint_dir']
                checkpoint_path = os.path.join(base_path, checkpoint_dir, f"best_{model_name}.pth")
                if os.path.exists(checkpoint_path):
                    try:
                        model = load_model_from_checkpoint(model, checkpoint_path)
                        print(f"成功加载检查点: {checkpoint_path}")
                    except Exception as e:
                        print(f"加载检查点失败: {e}")
                else:
                    print(f"检查点不存在: {checkpoint_path}")
                
                # 计算参数量
                params = count_parameters(model)
                formatted_params = format_params_count(params)
                
                # 添加到结果列表
                results.append({
                    'Dataset': dataset_name,
                    'Model': model_name,
                    'Total Parameters': params['total'],
                    'Trainable Parameters': params['trainable'],
                    'Non-trainable Parameters': params['non_trainable'],
                    'Total (formatted)': formatted_params['total'],
                    'Trainable (formatted)': formatted_params['trainable'],
                    'Non-trainable (formatted)': formatted_params['non_trainable']
                })
            except Exception as e:
                print(f"处理模型 {model_name} 时出错: {e}")
                continue
    
    # 转换为DataFrame并保存结果
    df = pd.DataFrame(results)
    
    # 按数据集和模型名称排序
    df = df.sort_values(['Dataset', 'Model'])
    
    # 保存到CSV
    df.to_csv('model_parameters.csv', index=False)
    
    # 打印结果表格
    print("\n模型参数统计:")
    print(df.to_string(index=False))

if __name__ == '__main__':
    main()