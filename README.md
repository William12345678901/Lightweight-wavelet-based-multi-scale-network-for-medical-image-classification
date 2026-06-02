<div align="center">

# LiteWaveNet

**Lightweight Wavelet-Based Medical Image Classification**

[![MICCAI](https://img.shields.io/badge/Venue-MICCAI-blue)](https://www.miccai.org/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10%2B-red)](https://pytorch.org/)

</div>

## Overview

LiteWaveNet introduces **MedDecompNet**, a lightweight medical image classification framework that leverages **wavelet decomposition** to extract multi-scale features. By combining discrete wavelet transform (DWT) with input-adaptive dynamic depthwise convolutions, the model achieves competitive accuracy with significantly fewer parameters. The framework also includes **SEDAR (Style-Enhanced Domain Adaptive Representation)** for robust cross-domain generalization.

### Key Contributions

- **Wavelet-based feature decomposition**: Haar wavelet transform separates low-frequency (content) and high-frequency (texture/edge) information for parallel processing.
- **Dynamic Depthwise Convolution**: Input-adaptive convolution kernels generated on-the-fly, reducing parameter count while maintaining expressiveness.
- **SEDAR framework**: Content/style disentanglement via contrastive learning for domain-adaptive medical image analysis.
- **Comprehensive benchmarking**: Evaluated against ResNet, ViT, EfficientNet, MaxViT, ShuffleNetV2, RegNet, and SwinTransformer on multiple medical imaging datasets.

## Architecture

### MedDecompNet

`	ext
Input (3x224x224)
  |
  v
Initial Conv (3->16, stride=2)
  |
  v
WaveletBlock1 (16ch) --- DWT -> [Low, Highx3] -> IDWT + Residual
  |
  v
MaxPool (2x2)
  |
  v
WaveletBlock2 (16ch) --- DWT -> [Low, Highx3] -> IDWT + Residual
  |
  v
Channel Expand (16->32)
  |
  v
WaveletBlock3 (32ch) --- DWT -> [Low, Highx3] -> IDWT + Residual
  |
  v
Global AvgPool -> FC(32->128) -> Dropout(0.2) -> FC(128->num_classes)
`

Each **WaveletBlock** performs:
1. **DWT (Haar)**: Decomposes input into 1 low-frequency and 3 high-frequency subbands
2. **DynamicDepthwiseConv**: Input-adaptive convolution on each subband
3. **BatchNorm + ReLU**: Normalization and activation
4. **IDWT**: Reconstructs the spatial feature map
5. **Residual connection**: Adds the original input via 1x1 convolution

### SEDAR (Style-Enhanced Domain Adaptive Representation)

A two-phase domain adaptation framework:
- **Phase 1**: Content encoder (pretrained ResNet50 backbone) + style encoder trained with contrastive loss (NT-Xent) to disentangle content from style.
- **Phase 2**: Joint training with a decoder for reconstruction, enabling robust cross-domain transfer.

## Datasets

| Dataset | Classes | Description |
|---------|---------|-------------|
| Brain Tumor Classification MRI Images | Multi-class | Brain MRI scans for tumor classification |
| Breast Ultrasound Images Dataset | benign / malignant | Breast ultrasound images for cancer screening |

Datasets are organized under datasets/ with the following structure:

`	ext
datasets/
├── Brain Tumor Classification MRI Images/
│   ├── 1/          # class 1 images
│   ├── 2/          # class 2 images
│   └── ...
└── Breast Ultrasound Images Dataset/
    ├── benign/
    └── malignant/
`

## Installation

### Requirements

`ash
pip install torch torchvision
pip install pytorch_wavelets      # wavelet transforms
pip install timm                  # pretrained backbones (SEDAR)
pip install scikit-learn seaborn matplotlib tqdm pandas pillow
`

### Environment

- Python >= 3.8
- PyTorch >= 1.10 (with CUDA recommended)

## Usage

### Training MedDecompNet

`ash
python train.py
`

This trains MedDecompNet alongside all baseline models (ResNet, ViT, EfficientNet, MaxViT, ShuffleNetV2, RegNet, SwinTransformer) on the configured datasets, and saves results as JSON.

### Training SEDAR (Phase 1 - Contrastive Pretraining)

`ash
python train_sedar_phase1.py
`

### Ablation Studies

`ash
python ablation.py
`

Tests variants of MedDecompNet:
- Without wavelet transform (standard convolutions only)
- Without dynamic depthwise convolution (standard depthwise conv)
- Different wavelet types and decomposition levels

### Sensitivity Analysis

`ash
python sensitivity.py
`

Explores hyperparameter sensitivity including wavelet levels, kernel sizes, and channel dimensions.

### Parameter Computation & Visualization

`ash
python para_compute.py    # compute parameter counts and FLOPs
python para_plot.py       # generate comparison plots
python pic.py             # visualize wavelet feature maps
`

## Project Structure

`	ext
MICCAI/
├── datasets.py              # Dataset classes and data loaders
├── ours.py                  # MedDecompNet core model
├── baseline_models.py       # Baseline implementations (ResNet, ViT, etc.)
├── train.py                 # Main training and evaluation pipeline
├── sedar_components.py      # SEDAR encoders and decoder
├── sedar_transforms.py      # Data augmentation for SEDAR
├── train_sedar_phase1.py    # SEDAR Phase 1 training
├── ablation.py              # Ablation study experiments
├── sensitivity.py           # Hyperparameter sensitivity analysis
├── split.py                 # Train/val/test data splitting
├── para_compute.py          # Model parameter/FLOPs computation
├── para_plot.py             # Parameter comparison plots
├── pic.py                   # Wavelet feature visualization
└── datasets/                # Medical imaging datasets
`

## Baselines

| Model | Type |
|-------|------|
| ResNet | CNN (Residual) |
| ViT | Vision Transformer |
| EfficientNet | CNN (Neural Architecture Search) |
| MaxViT | Hybrid CNN-Transformer |
| ShuffleNetV2 | Lightweight CNN |
| RegNet | CNN (Design Space) |
| SwinTransformer | Hierarchical Transformer |

## Citation

If you use this code in your research, please cite the corresponding paper.

## License

This project is for research purposes. Please refer to the paper for details.
