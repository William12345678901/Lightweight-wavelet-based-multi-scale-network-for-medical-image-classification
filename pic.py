import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

# 设置随机种子以确保结果可重复
torch.manual_seed(42)

# 定义动态深度卷积模块
class DynamicDepthwiseConv(nn.Module):
    def __init__(self, in_channels, kernel_size=3):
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
        x_unfold = F.unfold(x, self.kernel_size, padding=1)
        x_unfold = x_unfold.view(B, C, self.kernel_size**2, H, W)
        out = (x_unfold * kernel_params).sum(dim=2)
        return out

def save_tensor_as_image(tensor, filename):
    """将tensor保存为图像"""
    # 确保tensor在CPU上并转换为numpy数组
    if tensor.is_cuda:
        tensor = tensor.cpu()
    # 如果是单通道，复制三次变成三通道
    if tensor.shape[1] == 1:
        tensor = tensor.repeat(1, 3, 1, 1)
    # 标准化到[0,1]范围
    tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
    # 转换为numpy并调整维度顺序
    img = tensor[0].permute(1, 2, 0).numpy()
    # 保存图像
    plt.imsave(filename, img)

def process_and_visualize():
    # 1. 加载图像
    image = Image.open('02.jpeg')
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform(image).unsqueeze(0)  # 添加batch维度

    # 保存输入图像
    save_tensor_as_image(img_tensor, 'step1_input.png')

    # 2. DWT分解
    dwt = DWTForward(J=1, wave='haar')
    yl, yh = dwt(img_tensor)
    
    # 保存低频分量
    save_tensor_as_image(yl, 'step2_low_freq.png')
    
    # 保存三个高频分量
    for i in range(3):
        high_freq = yh[0][:,:,i,:,:]
        save_tensor_as_image(high_freq, f'step2_high_freq_{i+1}.png')

    # 3. 对低频分支应用DynamicDepthwiseConv
    dynamic_conv = DynamicDepthwiseConv(yl.shape[1])
    processed_low = dynamic_conv(yl)
    save_tensor_as_image(processed_low, 'step3_processed_low.png')

    # 4. BatchNorm + ReLU
    bn = nn.BatchNorm2d(processed_low.shape[1])
    processed_low = F.relu(bn(processed_low))
    save_tensor_as_image(processed_low, 'step4_bn_relu.png')

    # 5. 处理高频分支
    high_features = []
    for i in range(3):
        h = yh[0][:,:,i,:,:]
        dynamic_conv_h = DynamicDepthwiseConv(h.shape[1])
        h = dynamic_conv_h(h)
        bn_h = nn.BatchNorm2d(h.shape[1])
        h = F.relu(bn_h(h))
        high_features.append(h)
        save_tensor_as_image(h, f'step5_processed_high_{i+1}.png')

    # 6. IDWT重构
    idwt = DWTInverse(wave='haar')
    high_stack = torch.stack(high_features, dim=2)
    reconstructed = idwt((processed_low, [high_stack]))
    save_tensor_as_image(reconstructed, 'step6_reconstructed.png')

    # 7. 残差连接
    final_output = reconstructed + img_tensor
    save_tensor_as_image(final_output, 'step7_final_output.png')

if __name__ == '__main__':
    process_and_visualize()