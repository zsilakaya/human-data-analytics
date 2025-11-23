# Deep Learning Architectures for Blood Cell Classification

A comprehensive study comparing CNN architectures, attention mechanisms, and advanced deep learning approaches for automated blood cell classification using the BloodMNIST dataset.

## Project Overview

This project systematically evaluates deep learning architectures for classifying microscopic blood cell images across eight clinically relevant cell types. Through rigorous experimentation with baseline CNNs, attention mechanisms, and advanced architectures (ResNet and EfficientNet variants), we establish optimal design patterns for medical image classification.

### Key Findings

- **Best Performance**: EfficientCNN 1.0x achieves **97.90% test accuracy** with only **378K parameters**
- **Efficiency**: 2.59 accuracy per million parameters - exceptional parameter efficiency
- **Error Reduction**: 51% error rate reduction compared to attention mechanisms
- **Clinical Impact**: Significant improvement in diagnostic reliability for hematological analysis

## Dataset

**BloodMNIST** - Part of the MedMNIST collection
- **Total Images**: 17,092 microscopic blood cell images (64×64 RGB)
- **Classes**: 8 blood cell types
  - Basophils (7.13%)
  - Eosinophils (18.24%)
  - Erythroblasts (9.07%)
  - Lymphocytes (16.94%)
  - Monocytes (7.10%)
  - Neutrophils (8.31%)
  - Immature Granulocytes (19.48%)
  - Platelets (13.74%)
- **Splits**: 11,959 training / 1,712 validation / 3,421 test

## Architecture Implementations

### 1. Baseline CNNs
- **Shallow CNN** (822K params): 91.8% accuracy
- **Deep CNN** (684K params): 94.6% accuracy
- **Wide CNN** (1.55M params): 94.8% accuracy

### 2. Attention Mechanisms
- **Channel Attention**: 95.06% accuracy (2.49M params)
- **Spatial Attention**: 94.45% accuracy (2.47M params)
- **CBAM**: 94.56% accuracy (2.49M params)
- **Self-Attention**: 94.86% accuracy (2.55M params)
- **Multi-Attention**: 95.73% accuracy (2.57M params)

### 3. Advanced Architectures
- **EfficientCNN 1.0x**: **97.90% accuracy** (378K params) ⭐ Best
- **ResNet Medium**: 97.72% accuracy (1.13M params)
- **ResNet Small**: 97.37% accuracy (738K params)
- **EfficientCNN 1.5x**: 97.37% accuracy (1.14M params)

### 4. Hyperparameter Optimization
Systematic exploration of:
- **Activation functions**: GELU (+1.55%), Swish (+1.17%)
- **Optimizers**: Adam, AdamW, RMSprop, SGD
- **Kernel configurations**: [5,3,3], [3,5,3], [5,5,3]

## Methodology

### Processing Pipeline
1. **Dataset Exploration**: Comprehensive distribution and quality analysis
2. **Preprocessing**: Minimal transformations with adaptive class balancing
3. **Baseline Models**: Three CNN variants with varying depth/width
4. **Optimization**: Systematic hyperparameter exploration
5. **Attention Mechanisms**: Five distinct attention approaches
6. **Advanced Architectures**: ResNet and EfficientNet implementations

### Training Configuration
- **Hardware**: Google Colab with NVIDIA Tesla T4 GPU (16GB VRAM)
- **Framework**: TensorFlow/Keras
- **Optimizer**: Adam (lr=0.0001 for baseline, 0.001 for advanced)
- **Batch Size**: 32
- **Loss**: Sparse Categorical Crossentropy
- **Callbacks**: Early stopping, learning rate reduction

### Class Imbalance Handling
Adaptive class weighting with stabilization:
- Computed using `compute_class_weight` with 'balanced' strategy
- Maximum weight ratio capped at 3:1
- Square root smoothing applied when threshold exceeded
- Prevents training instability while addressing minority classes

## Key Results

### Performance Comparison

| Model | Accuracy | Parameters | Efficiency* | Training Time |
|-------|----------|------------|-------------|---------------|
| **EfficientCNN 1.0x** | **97.90%** | 378K | **2.59** | 6.5 min |
| ResNet Medium | 97.72% | 1.13M | 0.87 | 4.1 min |
| ResNet Small | 97.37% | 738K | 1.32 | 3.3 min |
| Multi-Attention | 95.73% | 2.57M | 0.37 | 4.5 min |
| Wide CNN (baseline) | 94.80% | 1.55M | 0.61 | 2.6 min |

*Efficiency = Accuracy per million parameters

### Architecture Insights

1. **Compound scaling outperforms attention**: Advanced CNNs achieve superior results with fewer parameters
2. **Parameter efficiency matters**: EfficientCNN 1.0x demonstrates optimal accuracy-efficiency trade-off
3. **Attention mechanisms limited for small images**: 64×64 images may not benefit significantly from attention
4. **Hyperparameter optimization provides modest gains**: Architecture selection more critical than fine-tuning

## Clinical Deployment Recommendations

### High-Performance Clinical Environment
- **Choice**: EfficientCNN 1.0x
- **Rationale**: Breakthrough accuracy (97.90%) with exceptional parameter efficiency
- **Use Case**: Primary diagnostic tool for hematological analysis

### Resource-Constrained Deployment
- **Choice**: ResNet Small
- **Rationale**: Excellent accuracy (97.37%) with fast training (3.3 min)
- **Use Case**: Edge devices, mobile applications, rapid screening

### Preliminary Screening
- **Choice**: Deep CNN
- **Rationale**: Good accuracy (94.6%) with minimal parameters (684K)
- **Use Case**: Initial triage where speed prioritized over maximum accuracy

## Installation & Requirements

```bash
# Core dependencies
tensorflow>=2.8.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
medmnist>=2.0.0
psutil  # For memory monitoring

# Install MedMNIST
pip install medmnist
```

## Reproducibility

All experiments conducted on Google Colab with:
- NVIDIA Tesla T4 GPU (16GB VRAM)
- TensorFlow 2.x
- Random seeds set for reproducibility
- Consistent training protocols within architecture categories

## Authors

- **Zeynep Sila Kaya** - MSc in Data Science, University of Padua
- **Aysenur Oya Ozen** - MSc in Data Science, University of Padua

## References

1. Yang et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification," Scientific Data, 2021
2. Woo et al., "CBAM: Convolutional block attention module," ECCV 2018
3. Hu et al., "Squeeze-and-excitation networks," CVPR 2018
4. Krizhevsky et al., "ImageNet classification with deep convolutional neural networks," NIPS 2012
5. Kingma & Ba, "Adam: A method for stochastic optimization," ICLR 2015
