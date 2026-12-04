# DINOv2 for Remote Sensing Image Classification

*A Comparative Study of Linear Probing, Full Fine-Tuning, and LoRA Adaptation*

## 1. Overview

This project investigates how a pretrained vision foundation model can be adapted to remote sensing image classification tasks under different fine-tuning strategies.

Using **DINOv2-small** as the visual backbone and the **EuroSAT RGB** dataset, three adaptation strategies are implemented and compared:

- Linear Probing
- Full Fine-Tuning
- Low-Rank Adaptation (LoRA)

The primary objective is to evaluate the trade-off between classification performance and the number of trainable parameters, with a particular focus on parameter-efficient adaptation.

## 2. Research Objectives

- Evaluate the transferability of pretrained visual foundation models to remote sensing imagery.
- Compare frozen-feature extraction, full-model adaptation, and parameter-efficient fine-tuning.
- Investigate whether LoRA can achieve competitive performance with substantially fewer trainable parameters.
- Analyze model generalization through validation metrics, test metrics, and confusion matrices.

## 3. Dataset and Model

| Component | Configuration |
|---|---|
| Dataset | EuroSAT RGB |
| Total Images | 27,000 |
| Number of Classes | 10 |
| Training Set | 18,900 |
| Validation Set | 4,050 |
| Test Set | 4,050 |
| Backbone | DINOv2-small (ViT-S/14) |
| Pretrained Weights | `facebook/dinov2-small` |
| Input Resolution | 224 × 224 |
| Feature Dimension | 384 |

**Classification Categories**

AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, and SeaLake.

## 4. Experimental Methods

### 4.1 Linear Probing

The pretrained DINOv2 backbone is frozen, and only a linear classification head is trained.

- Trainable parameters: 3,850
- Best epoch: 8

### 4.2 Full Fine-Tuning

All backbone parameters and the classification head are updated during training.

- Trainable parameters: 22,060,426
- Best epoch: 7

### 4.3 LoRA Fine-Tuning

LoRA adapters are inserted into the query and value projection layers (`q_proj` and `v_proj`) across all 12 Transformer attention layers.

Configuration:

- Rank (r): 8
- Alpha: 16
- Dropout: 0.1
- Trainable parameters, including classifier: 151,306
- Best epoch: 5

## 5. Experimental Results

### 5.1 Performance Comparison

| Method | Best Validation Accuracy | Test Accuracy | Macro F1 | Trainable Parameters |
|---|---:|---:|---:|---:|
| Linear Probing | 95.06% | 95.48% | 95.23% | 3,850 |
| Full Fine-Tuning | **98.35%** | **98.15%** | **98.09%** | 22,060,426 |
| LoRA Fine-Tuning | 97.83% | 98.12% | 98.07% | 151,306 |

### 5.2 Key Findings

**1. Strong transfer learning performance**

Linear Probing achieves 95.48% test accuracy, demonstrating that frozen DINOv2 representations provide a strong baseline for EuroSAT classification.

**2. Competitive parameter-efficient adaptation**

LoRA achieves 98.12% test accuracy, only 0.03 percentage points below Full Fine-Tuning.

**3. Significant reduction in trainable parameters**

Compared with Full Fine-Tuning, LoRA reduces the number of trainable parameters by approximately **99.31%**, while maintaining similar recorded classification performance.

These results suggest that parameter-efficient fine-tuning is a promising strategy for adapting pretrained vision models to remote sensing tasks.

## 6. Training Dynamics and Error Analysis

The LoRA training process was evaluated over 10 epochs.

- Training accuracy reached approximately 99.78%.
- Best validation accuracy was 97.83% at epoch 5.
- Validation loss increased during later training epochs, indicating potential overfitting.

The confusion matrix shows strong performance across all ten classes.

PermanentCrop was among the more challenging categories, with some confusion involving HerbaceousVegetation and AnnualCrop.

## 7. Visual Results

### LoRA Training Curves

![LoRA Training Curves](lora_training_curves.png)

### LoRA Confusion Matrix

![LoRA Confusion Matrix](lora_confusion_matrix.png)

## 8. Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- PEFT
- DINOv2
- Scikit-learn
- Pandas
- Matplotlib
- Seaborn
- Kaggle GPU Environment

## 9. Reproducibility and Limitations

The current results are preliminary experimental findings.

Following a Kaggle session reset, the original Linear Probing and Full Fine-Tuning checkpoints and training histories were lost. Their reported metrics were reconstructed from previously recorded experimental results.

The dataset split was also reconstructed using the same random seed and stratified splitting procedure, but exact identity with the original split membership could not be verified.

Therefore, a controlled rerun of all three methods using one fixed split file is required for a strictly reproducible comparison. The reported results are based on one recorded run and do not include multi-seed statistical analysis.

## 10. Future Research Directions

- Extend parameter-efficient fine-tuning experiments to additional PEFT configurations.
- Investigate multimodal scientific image retrieval using DINOv2 embeddings.
- Integrate FAISS for efficient vector similarity search.
- Evaluate retrieval performance using Recall@K and mean Average Precision (mAP).
- Explore scientific multimodal retrieval and RAG applications in environmental research, including remote sensing and environmental monitoring.

## 11. Research Relevance

This project provides hands-on experience in adapting pretrained vision foundation models to scientific imaging tasks.

It establishes a practical foundation for further research in:

- Vision Foundation Models
- Parameter-Efficient Fine-Tuning
- Scientific Machine Learning
- Remote Sensing
- Multimodal Representation Learning
- Scientific Information Retrieval

---

**Research Focus:** Foundation Model Adaptation · PEFT · Scientific Imaging · Remote Sensing

**Status:** Three adaptation strategies implemented and experimentally evaluated.
