import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse  # 需要安装pytorch_wavelets

class DynamicDepthwiseConv(nn.Module):
    """动态深度卷积模块，生成输入自适应的卷积核"""
    def __init__(self, in_channels, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_params = nn.Sequential(
            nn.Conv2d(in_channels, 16, 1),  # 参数生成网络
            nn.ReLU(),
            nn.Conv2d(16, in_channels * kernel_size**2, 1)
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
        # 生成动态卷积核参数 [B, C*k*k, H, W]
        kernel_params = self.conv_params(x)
        kernel_params = kernel_params.view(B, C, self.kernel_size**2, H, W)
        
        # 展开输入特征图进行卷积计算
        x_unfold = F.unfold(x, self.kernel_size, padding=1)  # [B, C*k*k, H*W]
        x_unfold = x_unfold.view(B, C, self.kernel_size**2, H, W)
        
        # 逐点卷积计算 [B, C, H, W]
        out = (x_unfold * kernel_params).sum(dim=2)
        return out

class WaveletBlock(nn.Module):
    """小波多尺度特征块，带残差连接"""
    def __init__(self, in_channels):
        super().__init__()
        self.dwt = DWTForward(J=1, wave='haar')  # 一级小波分解
        self.idwt = DWTInverse(wave='haar')  # 小波重构
        self.conv_low = nn.Sequential(
            DynamicDepthwiseConv(in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.conv_high = nn.ModuleList([
            nn.Sequential(
                DynamicDepthwiseConv(in_channels),
                nn.BatchNorm2d(in_channels),
                nn.ReLU()
            ) for _ in range(3)  # 处理LH, HL, HH三个高频子带
        ])
        # 添加1x1卷积用于残差连接
        self.shortcut = nn.Conv2d(in_channels, in_channels, 1)
    
    def forward(self, x):
        identity = self.shortcut(x)  # 保存残差连接
        
        # 小波分解
        yl, yh = self.dwt(x)
        yl = self.conv_low(yl)
        
        # 处理高频子带
        high_features = []
        for i in range(3):
            h = self.conv_high[i](yh[0][:,:,i,:,:])
            high_features.append(h)
        
        # 小波重构
        high_stack = torch.stack(high_features, dim=2)
        x = self.idwt((yl, [high_stack]))
        
        # 添加残差连接
        return x + identity

class MedDecompNet(nn.Module):
    """基于小波分解的医学图像分类模型，带残差连接"""
    def __init__(self, num_classes=2):
        super().__init__()
        
        # 初始卷积层
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        
        # 第一个WaveletBlock和池化
        self.block1 = WaveletBlock(16)
        self.pool1 = nn.MaxPool2d(2)
        
        # 第二个WaveletBlock
        self.block2 = WaveletBlock(16)
        
        # 通道扩增和第三个WaveletBlock
        self.channel_expand = nn.Conv2d(16, 32, 1)
        self.block3 = WaveletBlock(32)
        
        # 全局池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # 初始特征提取
        x = self.init_conv(x)
        
        # 第一个block和池化
        x = self.block1(x)
        x = self.pool1(x)
        
        # 第二个block（带残差）
        identity = x
        x = self.block2(x)
        x = x + identity  # 残差连接
        
        # 通道扩增和第三个block
        x = self.channel_expand(x)
        x = self.block3(x)
        
        # 全局池化和分类
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)