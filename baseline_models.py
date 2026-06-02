import torch
import torch.nn as nn
import math
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.optim as optim
import time
import numpy as np
import os
import matplotlib.pyplot as plt
from datasets import get_dataset, get_dataloader

# ResNet实现
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=3, in_channels=3):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

# ViT实现
class ViT(nn.Module):
    def __init__(self, num_classes=3, in_channels=3):
        super().__init__()
        # 基本参数设置
        self.patch_size = 16
        self.embed_dim = 768
        self.num_heads = 12
        self.dropout = 0.1
        self.num_layers = 12
        
        # Patch Embedding
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size),
            Rearrange('b c h w -> b (h w) c')
        )
        
        # Position Embedding
        self.pos_embed = nn.Parameter(torch.randn(1, (224 // self.patch_size) ** 2 + 1, self.embed_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=4 * self.embed_dim,
            dropout=self.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False  # 改为False以避免warning
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=self.num_layers,
            enable_nested_tensor=True
        )
        
        # MLP Head
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, num_classes)
        )
        
        self.dropout = nn.Dropout(self.dropout)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        # 初始化卷积层
        nn.init.kaiming_normal_(self.patch_embed[0].weight)
        if self.patch_embed[0].bias is not None:
            nn.init.zeros_(self.patch_embed[0].bias)
        
        # 初始化MLP头
        if isinstance(self.mlp_head[-1], nn.Linear):
            nn.init.kaiming_normal_(self.mlp_head[-1].weight)
            nn.init.zeros_(self.mlp_head[-1].bias)
    
    def forward(self, x):
        # Patch Embedding: (B, C, H, W) -> (B, N, E)
        x = self.patch_embed(x)
        
        # 添加分类token
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # 添加位置编码
        x = x + self.pos_embed
        
        # Transformer编码
        x = self.dropout(x)
        x = self.transformer(x)
        
        # 使用CLS token进行分类
        x = x[:, 0]
        x = self.mlp_head(x)
        
        return x

class Rearrange(nn.Module):
    def __init__(self, pattern):
        super().__init__()
        self.pattern = pattern

    def forward(self, x):
        return x.flatten(2).transpose(1, 2)

# EfficientNet简化版实现
class MBConv(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(MBConv, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.SiLU())
        
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class EfficientNet(nn.Module):
    def __init__(self, num_classes=3, in_channels=3):
        super(EfficientNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = nn.SiLU()

        self.layers = nn.Sequential(
            MBConv(32, 16, 1, 1),
            MBConv(16, 24, 2, 6),
            MBConv(24, 24, 1, 6),
            MBConv(24, 40, 2, 6),
            MBConv(40, 40, 1, 6),
            MBConv(40, 80, 2, 6),
            MBConv(80, 80, 1, 6),
            MBConv(80, 112, 1, 6),
            MBConv(112, 192, 2, 6),
            MBConv(192, 192, 1, 6),
            MBConv(192, 320, 1, 6),
        )

        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        self.act2 = nn.SiLU()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.layers(x)
        x = self.act2(self.bn2(self.conv2(x)))
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# MaxViT实现
class MaxViTBlock(nn.Module):
    def __init__(self, dim, num_heads=8, window_size=7, mlp_ratio=4.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )
        self.window_size = window_size

    def forward(self, x):
        B, C, H, W = x.shape
        
        # Window partition
        x = x.permute(0, 2, 3, 1)  # B, H, W, C
        x = x.view(B, H//self.window_size, self.window_size, 
                  W//self.window_size, self.window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(-1, self.window_size*self.window_size, C)
        
        # Self attention
        shortcut = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)
        x = shortcut + x
        
        # MLP
        x = x + self.mlp(self.norm2(x))
        
        # Reverse window partition
        x = x.view(B, H//self.window_size, W//self.window_size, 
                  self.window_size, self.window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, H, W, C)
        x = x.permute(0, 3, 1, 2)
        return x

class MaxViT(nn.Module):
    def __init__(self, num_classes=3, in_channels=3, depths=[2, 2, 6, 2], dims=[64, 128, 256, 512]):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], 7, stride=4, padding=3),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU()
        )
        
        self.stages = nn.ModuleList()
        for i in range(len(depths)):
            stage = nn.Sequential(
                *[MaxViTBlock(dims[i]) for _ in range(depths[i])]
            )
            if i < len(depths)-1:
                stage.append(nn.Sequential(
                    nn.Conv2d(dims[i], dims[i+1], 2, stride=2),
                    nn.BatchNorm2d(dims[i+1]),
                    nn.ReLU()
                ))
            self.stages.append(stage)
        
        self.norm = nn.LayerNorm(dims[-1])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.pool(x).flatten(1)
        x = self.norm(x)
        x = self.head(x)
        return x

# ShuffleNetV2简化版实现
class ShuffleBlock(nn.Module):
    def __init__(self, groups=2):
        super(ShuffleBlock, self).__init__()
        self.groups = groups

    def forward(self, x):
        N, C, H, W = x.size()
        g = self.groups
        return x.view(N, g, C//g, H, W).permute(0, 2, 1, 3, 4).reshape(N, C, H, W)

class ShuffleNetUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(ShuffleNetUnit, self).__init__()
        self.stride = stride
        
        if stride == 2:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1, groups=in_channels),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, out_channels//2, 1),
                nn.BatchNorm2d(out_channels//2),
                nn.ReLU(inplace=True)
            )
            
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels//2, 1),
                nn.BatchNorm2d(out_channels//2),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels//2, out_channels//2, 3, stride=2, padding=1, groups=out_channels//2),
                nn.BatchNorm2d(out_channels//2),
                nn.Conv2d(out_channels//2, out_channels//2, 1),
                nn.BatchNorm2d(out_channels//2),
                nn.ReLU(inplace=True)
            )
        else:
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels//2, in_channels//2, 1),
                nn.BatchNorm2d(in_channels//2),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels//2, in_channels//2, 3, padding=1, groups=in_channels//2),
                nn.BatchNorm2d(in_channels//2),
                nn.Conv2d(in_channels//2, in_channels//2, 1),
                nn.BatchNorm2d(in_channels//2),
                nn.ReLU(inplace=True)
            )
    
    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        out = ShuffleBlock()(out)
        return out

class ShuffleNetV2(nn.Module):
    def __init__(self, num_classes=3, in_channels=3):
        super(ShuffleNetV2, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True)
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.stage2 = nn.Sequential(
            ShuffleNetUnit(24, 116, 2),
            ShuffleNetUnit(116, 116, 1),
            ShuffleNetUnit(116, 116, 1),
            ShuffleNetUnit(116, 116, 1)
        )
        
        self.stage3 = nn.Sequential(
            ShuffleNetUnit(116, 232, 2),
            ShuffleNetUnit(232, 232, 1),
            ShuffleNetUnit(232, 232, 1),
            ShuffleNetUnit(232, 232, 1)
        )
        
        self.stage4 = nn.Sequential(
            ShuffleNetUnit(232, 464, 2),
            ShuffleNetUnit(464, 464, 1),
            ShuffleNetUnit(464, 464, 1),
            ShuffleNetUnit(464, 464, 1)
        )
        
        self.conv5 = nn.Sequential(
            nn.Conv2d(464, 1024, 1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )
        
        self.fc = nn.Linear(1024, num_classes)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = x.mean([2, 3])  # globalpool
        x = self.fc(x)
        return x

# SqueezeNet简化版实现
class Fire(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        super(Fire, self).__init__()
        self.squeeze = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_channels, kernel_size=1),
            nn.BatchNorm2d(squeeze_channels),
            nn.ReLU(inplace=True)
        )
        self.expand1x1 = nn.Sequential(
            nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1),
            nn.BatchNorm2d(expand1x1_channels),
            nn.ReLU(inplace=True)
        )
        self.expand3x3 = nn.Sequential(
            nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(expand3x3_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.squeeze(x)
        return torch.cat([self.expand1x1(x), self.expand3x3(x)], 1)

class SqueezeNet(nn.Module):
    def __init__(self, num_classes=3, in_channels=3):
        super(SqueezeNet, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 96, kernel_size=7, stride=2),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            Fire(96, 16, 64, 64),
            Fire(128, 16, 64, 64),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            Fire(128, 32, 128, 128),
            Fire(256, 32, 128, 128),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            Fire(256, 48, 192, 192),
            Fire(384, 48, 192, 192),
            Fire(384, 64, 256, 256),
            Fire(512, 64, 256, 256),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(512, num_classes, kernel_size=1),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x.view(x.size(0), -1)

# UNet实现
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # 处理输入尺寸不匹配的情况
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        x1 = nn.functional.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                                  diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, num_classes=3, in_channels=3, bilinear=True):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        factor = 2 if bilinear else 1

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024 // factor)
        
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        
        # 替换原来的输出层，添加分类头
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化
            nn.Flatten(),  # 展平
            nn.Linear(64, 256),  # 全连接层
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)  # 最终分类层
        )

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        # 使用分类头而不是逐像素预测
        x = self.classifier(x)
        return x

# DropPath实现
def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor

class DropPath(nn.Module):
    def __init__(self, drop_prob=None, scale_by_keep=True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

# 模型参数统计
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

# 模型训练函数
def train_model(model_name, model, train_loader, val_loader, num_epochs=50, device='cuda', 
                patience=10, save_dir='checkpoints'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    model = model.to(device)
    best_val_acc = 0.0
    best_model_path = ''
    patience_counter = 0
    train_losses = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)
        
        # 验证
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        val_accuracies.append(val_acc)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # 删除之前的最佳模型
            if best_model_path and os.path.exists(best_model_path):
                os.remove(best_model_path)
            # 保存新的最佳模型
            best_model_path = os.path.join(save_dir, f'{model_name}_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_loss': train_loss,
            }, best_model_path)
        else:
            patience_counter += 1
        
        print(f'{model_name} Epoch [{epoch+1}/{num_epochs}], '
              f'Train Loss: {train_loss:.4f}, '
              f'Val Loss: {val_loss/len(val_loader):.4f}, '
              f'Val Acc: {val_acc:.2f}%, '
              f'Best Val Acc: {best_val_acc:.2f}%')
        
        # 早停
        if patience_counter >= patience:
            print(f'Early stopping triggered after {epoch + 1} epochs')
            break
        
        scheduler.step()
    
    # 保存训练历史
    history = {
        'train_losses': train_losses,
        'val_accuracies': val_accuracies,
        'best_val_acc': best_val_acc
    }
    history_path = os.path.join(save_dir, f'{model_name}_history.pth')
    torch.save(history, history_path)
    
    return best_val_acc, train_losses, val_accuracies, best_model_path

# 主函数
def main():
    """
    测试各个模型在不同数据集上的表现
    """
    # 基本设置
    batch_size = 32
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 数据集配置
    datasets_config = {
        'covid': {
            'path': 'datasets/Covid-19 Image Dataset',
            'num_classes': 3,
            'in_channels': 3,
            'has_split': True
        },
        'leukemia': {
            'path': 'datasets/Leukemia Classification',
            'num_classes': 2,
            'in_channels': 3,
            'has_split': True
        },
        'brain_tumor': {
            'path': 'datasets/Brain Tumor Classification MRI Images',
            'num_classes': 3,
            'in_channels': 3,
            'has_split': True
        },
        'kvasir': {
            'path': 'datasets/kvasir-dataset',
            'num_classes': 8,
            'in_channels': 3,
            'has_split': False
        },
        'breast': {
            'path': 'datasets/Breast Ultrasound Images Dataset',
            'num_classes': 3,
            'in_channels': 3,
            'has_split': False
        }
    }
    
    # 模型配置
    models = {
        'resnet': lambda nc, ic: ResNet(BasicBlock, [2, 2, 2, 2], num_classes=nc, in_channels=ic),
        'vit': lambda nc, ic: ViT(num_classes=nc, in_channels=ic),
        'efficientnet': lambda nc, ic: EfficientNet(num_classes=nc, in_channels=ic),
        'mobilevit': lambda nc, ic: MobileViTv2(num_classes=nc, in_channels=ic),
        'maxvit': lambda nc, ic: MaxViT(num_classes=nc, in_channels=ic),
        'shufflenet': lambda nc, ic: ShuffleNetV2(num_classes=nc, in_channels=ic),
        'squeezenet': lambda nc, ic: SqueezeNet(num_classes=nc, in_channels=ic),
        'unet': lambda nc, ic: UNet(num_classes=nc, in_channels=ic)
    }
    
    # 遍历每个数据集
    for dataset_name, dataset_info in datasets_config.items():
        print(f"\n{'='*50}")
        print(f"Testing on {dataset_name} dataset")
        print(f"{'='*50}")
        
        # 加载数据集
        try:
            train_dataset = get_dataset(
                dataset_name,
                dataset_info['path'],
                split='train'
            )
            train_loader = get_dataloader(
                train_dataset,
                batch_size=batch_size
            )
            print(f"Successfully loaded {dataset_name} dataset")
            print(f"Number of training samples: {len(train_dataset)}")
            
            # 获取一个批次的数据用于测试
            data, labels = next(iter(train_loader))
            print(f"Batch shape: {data.shape}")
            print(f"Labels shape: {labels.shape}")
            print(f"Label range: {labels.min().item()} to {labels.max().item()}")
            
            # 测试每个模型
            for model_name, model_fn in models.items():
                print(f"\nTesting {model_name}...")
                try:
                    # 创建模型
                    model = model_fn(
                        dataset_info['num_classes'],
                        dataset_info['in_channels']
                    ).to(device)
                    
                    # 将数据移到设备上
                    data = data.to(device)
                    
                    # 前向传播测试
                    with torch.no_grad():
                        output = model(data)
                    
                    print(f"Input shape: {data.shape}")
                    print(f"Output shape: {output.shape}")
                    
                    # 计算参数量
                    num_params = count_parameters(model)
                    print(f"Number of parameters: {format_params_count(num_params)}")
                    
                except Exception as e:
                    print(f"Error testing {model_name}: {str(e)}")
                
        except Exception as e:
            print(f"Error loading {dataset_name} dataset: {str(e)}")
            continue

if __name__ == '__main__':
    main()

# MLP-Mixer实现
class MixerBlock(nn.Module):
    def __init__(self, dim, num_patches, token_dim, channel_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mix = nn.Sequential(
            nn.Linear(num_patches, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, num_patches)
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mix = nn.Sequential(
            nn.Linear(dim, channel_dim),
            nn.GELU(),
            nn.Linear(channel_dim, dim)
        )

    def forward(self, x):
        # x shape: (B, N, C)
        # token mixing
        skip = x
        x = self.norm1(x)  # (B, N, C)
        x = x.transpose(1, 2)  # (B, C, N)
        x = self.token_mix(x)  # (B, C, N)
        x = x.transpose(1, 2)  # (B, N, C)
        x = x + skip

        # channel mixing
        skip = x
        x = self.norm2(x)  # (B, N, C)
        x = self.channel_mix(x)  # (B, N, C)
        x = x + skip
        return x

class MLPMixer(nn.Module):
    def __init__(self, num_classes=3, in_channels=3, image_size=224, patch_size=16,
                 dim=512, depth=8, token_dim=256, channel_dim=2048):
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, dim, patch_size, patch_size),
            Rearrange('b c h w -> b (h w) c')
        )

        self.blocks = nn.Sequential(
            *[MixerBlock(dim, self.num_patches, token_dim, channel_dim) for _ in range(depth)]
        )

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)     # (B, C, N)
        x = x.transpose(1, 2)      # (B, N, C)
        x = self.blocks(x)          # (B, N, C)
        x = self.norm(x)            # (B, N, C)
        x = x.mean(dim=1)           # (B, C)
        x = self.head(x)            # (B, num_classes)
        return x

# RegNet实现
class RegNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, groups=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = torch.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out

class RegNet(nn.Module):
    def __init__(self, num_classes=3, in_channels=3):
        super().__init__()
        # RegNetY-4GF configuration
        depths = [2, 6, 12, 2]
        widths = [128, 256, 512, 1024]
        groups = [16, 16, 16, 16]
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.in_channels = 32
        self.stages = nn.ModuleList([
            self._make_stage(widths[0], depths[0], groups[0], stride=2),
            self._make_stage(widths[1], depths[1], groups[1], stride=2),
            self._make_stage(widths[2], depths[2], groups[2], stride=2),
            self._make_stage(widths[3], depths[3], groups[3], stride=2)
        ])

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(widths[3], num_classes)

    def _make_stage(self, out_channels, depth, groups, stride):
        blocks = []
        blocks.append(RegNetBlock(self.in_channels, out_channels, stride, groups))
        self.in_channels = out_channels
        for _ in range(depth - 1):
            blocks.append(RegNetBlock(self.in_channels, out_channels, 1, groups))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# Swin Transformer实现
class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # [W, W]
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # 定义相对位置编码
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads))
        
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0)
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x):
        B_, N, C = x.shape  # B_ = B * num_windows
        
        # qkv projection
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B_, num_heads, N, N)

        # add relative position bias
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1)  # (Wh*Ww, Wh*Ww, num_heads)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # (num_heads, Wh*Ww, Wh*Ww)
        attn = attn + relative_position_bias.unsqueeze(0)

        # softmax
        attn = attn.softmax(dim=-1)

        # attention output
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        
        return x

class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )

    def forward(self, x, H, W):
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # pad feature maps
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = torch.nn.functional.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        
        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # (B*nW, Wh*Ww, C)
        
        # attention
        attn_windows = self.attn(x_windows)  # (B*nW, Wh*Ww, C)

        # merge windows
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # (B, H', W', C)

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x, H, W

def window_partition(x, window_size):
    """
    将特征图划分为不重叠的窗口
    Args:
        x: (B, H, W, C)
        window_size: window size
    Returns:
        windows: (B*num_windows, window_size*window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, 
              W // window_size, window_size, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = x.view(-1, window_size * window_size, C)
    return x

def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, 
                    window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class PatchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        # padding
        if H % self.patch_size != 0:
            pad_h = self.patch_size - H % self.patch_size
        else:
            pad_h = 0
        if W % self.patch_size != 0:
            pad_w = self.patch_size - W % self.patch_size
        else:
            pad_w = 0
        if pad_h > 0 or pad_w > 0:
            x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h))
        
        x = self.proj(x)  # B, C, H/p, W/p
        H, W = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)  # B, H*W, C
        x = self.norm(x)
        return x, H, W

class PatchMerging(nn.Module):
    """Patch Merging Layer.
    Args:
        dim (int): Number of input channels.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        """Forward function.
        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
        """
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        x = x.view(B, H, W, C)

        # padding
        pad_input = (H % 2 == 1) or (W % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        return x, H // 2, W // 2

class SwinTransformer(nn.Module):
    def __init__(self, num_classes=3, in_channels=3, embed_dim=96, depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24], window_size=7, patch_size=4):
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(patch_size=patch_size, in_chans=in_channels, embed_dim=embed_dim)
        
        # build layers
        self.layers = nn.ModuleList()
        curr_dim = embed_dim
        for i_layer in range(len(depths)):
            # Add Transformer blocks
            layer = nn.ModuleList([
                SwinTransformerBlock(
                    dim=curr_dim,
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2
                )
                for i in range(depths[i_layer])
            ])
            self.layers.append(layer)
            
            # Add patch merging layer
            if i_layer < len(depths) - 1:
                layer = PatchMerging(curr_dim)
                curr_dim = curr_dim * 2
                self.layers.append(layer)

        self.norm = nn.LayerNorm(curr_dim)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(curr_dim, num_classes)
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x, H, W = self.patch_embed(x)  # (B, H*W, C)
        
        for i, layer in enumerate(self.layers):
            if isinstance(layer, nn.ModuleList):
                # Transformer blocks
                for blk in layer:
                    x, H, W = blk(x, H, W)
            else:
                # Patch Merging
                x, H, W = layer(x, H, W)
        
        x = self.norm(x)  # (B, L, C)
        x = x.transpose(1, 2)  # (B, C, L)
        x = self.avgpool(x)  # (B, C, 1)
        x = torch.flatten(x, 1)  # (B, C)
        x = self.head(x)
        
        return x