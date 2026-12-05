# Parameter-Efficient Fine-Tuning of DINOv2 for
# Remote Sensing Image Classification

## 1. Abstract

This project investigates three transfer-learning strategies for
remote sensing image classification using DINOv2-small (ViT-S/14):
Linear Probing, Full Fine-tuning, and LoRA Fine-tuning.

Experiments were conducted on the RGB version of the EuroSAT dataset.
The objective was to compare classification performance and the number
of trainable parameters under different adaptation strategies.

Full Fine-tuning achieved the highest recorded test accuracy of 98.15%.
LoRA achieved 98.12% test accuracy while updating substantially fewer
parameters. These results provide preliminary evidence that parameter-
efficient adaptation can approach full fine-tuning performance on this
classification task.

## 2. Dataset

- Dataset: EuroSAT RGB
- Total images: 27,000
- Number of classes: 10
- Input resolution: 224 x 224
- Split strategy: stratified 70% / 15% / 15%
- Training images: 18,900
- Validation images: 4,050
- Test images: 4,050
- Random seed used for the reconstructed split: 42

Classes:
AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial,
Pasture, PermanentCrop, Residential, River, SeaLake.

## 3. Model

- Backbone: DINOv2-small (ViT-S/14)
- Pretrained model: facebook/dinov2-small
- Backbone parameters: approximately 22.06 million
- Hidden dimension: 384
- Classification head: Linear(384, 10)

The pretrained DINOv2 backbone was used as the visual feature extractor.

## 4. Experimental Methods

### 4.1 Linear Probing

The pretrained DINOv2 backbone was frozen.
Only the linear classification head was trained.

- Epochs: 10
- Optimizer: AdamW
- Learning rate: 1e-3
- Weight decay: 1e-4
- Trainable parameters: 3,850
- Best epoch: 8

### 4.2 Full Fine-tuning

All DINOv2 backbone parameters and the classification head were updated.

- Epochs: 10
- Optimizer: AdamW
- Backbone learning rate: 1e-5
- Classifier learning rate: 1e-4
- Weight decay: 1e-4
- Mixed precision: FP16
- Trainable parameters: 22,060,426
- Best epoch: 7

### 4.3 LoRA Fine-tuning

LoRA adapters were inserted into the query and value projections
(q_proj and v_proj) of all 12 attention layers.

- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.1
- Epochs: 10
- Optimizer: AdamW
- LoRA learning rate: 1e-4
- Classifier learning rate: 1e-3
- Weight decay: 1e-4
- Mixed precision: FP16
- Trainable parameters, including classifier: 151,306
- Best epoch: 5

## 5. Experimental Results

| Method | Best Epoch | Best Validation Accuracy | Test Accuracy | Macro F1 | Trainable Parameters |
|---|---:|---:|---:|---:|---:|
| Linear Probing | 8 | 95.06% | 95.48% | 95.23% | 3,850 |
| Full Fine-tuning | 7 | 98.35% | 98.15% | 98.09% | 22,060,426 |
| LoRA Fine-tuning | 5 | 97.83% | 98.12% | 98.07% | 151,306 |

LoRA reduced the number of trainable parameters by approximately
99.31% compared with Full Fine-tuning, while its recorded test accuracy
was 0.03 percentage points lower.

The LoRA test accuracy was independently checked against the confusion
matrix: 3,974 correct predictions out of 4,050 test samples,
corresponding to 98.1235%.

## 6. Training Dynamics

The LoRA training accuracy increased throughout training and reached
approximately 99.78%.

However, validation loss generally increased after the early epochs,
while validation accuracy fluctuated. The best validation accuracy
was recorded at epoch 5 (97.827%).

This pattern suggests overfitting. Selecting the best validation
checkpoint rather than the final epoch was therefore appropriate.

## 7. Error Analysis

The LoRA confusion matrix indicates strong classification performance
across the ten classes.

PermanentCrop was a relatively challenging class, with 355 correct
predictions out of 375. Confusions were observed particularly with
HerbaceousVegetation and AnnualCrop.

AnnualCrop also showed some confusion with PermanentCrop.

These errors may be related to visual similarities in vegetation
coverage, texture, and spatial patterns. This is a possible
interpretation, not a verified causal explanation.

## 8. Discussion

The experiments show three different adaptation behaviors:

1. Linear Probing provides a computationally economical baseline,
   but its performance is lower than the fine-tuning approaches.
2. Full Fine-tuning achieves the highest recorded test accuracy,
   at the cost of updating the entire model.
3. LoRA achieves a similar recorded test accuracy with a much smaller
   number of trainable parameters.

The results suggest that PEFT is a promising adaptation strategy
for this remote sensing classification task.

However, these results do not establish that LoRA is universally
equivalent to Full Fine-tuning or that the same performance will
generalize to other scientific imaging tasks.

## 9. Limitations and Reproducibility

There are important limitations to the current comparison.

- The original Linear Probing and Full Fine-tuning checkpoints and
  training histories were lost after a Kaggle session reset.
- Their result JSON files were reconstructed from previously recorded
  metrics.
- The dataset split was reconstructed after the session reset using
  the same random seed and stratified splitting procedure.
- Exact identity between the reconstructed split and the original
  split membership could not be verified.
- Results are based on a single recorded run and do not include
  multi-seed statistical analysis.

Therefore, the three-method comparison should be treated as
preliminary. A rigorous follow-up should freeze one split file and
rerun all three methods under controlled conditions.

## 10. Relevance to Scientific Foundation Models

This project provides practical experience in:

- Transfer learning with a pretrained vision foundation model.
- Linear probing and full-model fine-tuning.
- Parameter-efficient fine-tuning with LoRA.
- Validation-based checkpoint selection.
- Classification metrics and confusion-matrix analysis.
- Comparing adaptation performance against trainable parameter cost.

These skills are relevant to research on adapting multimodal
foundation models to scientific data.

A natural next step is to extend the experiments toward scientific
retrieval and multimodal tasks, and to investigate PEFT methods
under limited computational budgets.
