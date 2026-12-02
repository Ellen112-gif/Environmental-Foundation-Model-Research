# DINOv2 for Remote Sensing Image Classification

*A Comparative Study of Foundation Model Adaptation Strategies*

## 1. Research Motivation

Investigating how pretrained visual foundation models can be adapted to scientific and remote sensing image classification tasks.

## 2. Dataset & Model

- **Dataset:** EuroSAT RGB
- **Model:** DINOv2 ViT-S/14
- **Classes:** 10
- **Images:** 27,000

## 3. Experimental Methods

- Linear Probing
- Full Fine-tuning
- LoRA Fine-tuning *(Planned)*

## 4. Preliminary Results

| Method | Test Accuracy |
|---|---:|
| Linear Probing | 95.65% |
| Full Fine-tuning | **97.83%** |

## 5. Future Work

- Parameter-efficient fine-tuning (LoRA)
- Scientific image retrieval with FAISS
- Retrieval evaluation using Recall@K and mAP
