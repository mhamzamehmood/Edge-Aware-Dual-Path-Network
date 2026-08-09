# Edge-Aware Dual-Path Network for Medical Image Classification

Official code release for the paper:

**Muhammad Hamza Mehmood, Xinming Zhang, and Emmanuel U. Ugwu, "Edge-aware dual path network for medical image classification," _Machine Vision and Applications_, 37, Article 30 (2026).**

**Paper:** https://doi.org/10.1007/s00138-026-01790-4

This repository provides a cleaned implementation of the edge-aware dual-path model used in our study. The method combines learnable structural features with texture features extracted by a partial ResNet50 backbone, then fuses both streams through the lightweight Dual-Gated Feature Interaction Module (LightDGFIM).

## Architecture

```text
Medical image
     │
     ├──────────────► Learnable edge branch ───────────────┐
     │                                                     │
     └──────────────► Partial ResNet50 texture branch ─────┤
                                                           ▼
                                                     LightDGFIM
                                                           │
                                                      Transition
                                                           │
                                                     LightDGFIM
                                                           │
                                                Residual + attention
                                                           │
                                                      Classifier
```

### Main components

- **Learnable edge branch** for structural and boundary-sensitive features.
- **Partial ResNet50 texture branch** for semantic texture representation.
- **LightDGFIM** for cross-attention-based feature interaction with learned gating.
- **Two-stage feature fusion** before the final classification head.
- **Focal loss, AdamW, learning-rate warmup, gradient clipping, and early stopping** in the training pipeline.

The published study evaluates the framework on medical-image classification tasks involving **Alzheimer's disease, eye cataract, and pneumonia**.

## Repository structure

```text
.
├── README.md
├── model.py
├── train.py
├── requirements.txt
└── .gitignore
```

The repository is intentionally compact: `model.py` contains the proposed architecture, while `train.py` contains data loading, augmentation, training, validation, and test evaluation.

## Installation

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/<YOUR-USERNAME>/Edge-Aware-Dual-Path-Network.git
cd Edge-Aware-Dual-Path-Network

python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset organization

Prepare each binary classification dataset in the following form:

```text
dataset/
├── train/
│   ├── class_0/
│   └── class_1/
└── test/
    ├── class_0/
    └── class_1/
```

The class-folder names may be changed. `torchvision.datasets.ImageFolder` assigns class indices alphabetically, so keep the same folder names in both `train/` and `test/`.

Datasets are **not redistributed in this repository**. Please obtain them from their original sources and comply with their individual licenses/terms.

## Training

Example:

```bash
python train.py --data path/to/dataset
```

