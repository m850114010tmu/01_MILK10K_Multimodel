# MILK10K Challenge — Skin Lesion Multi‑Classification (ISIC)
 
A deep‑learning pipeline for **multi‑label classification of skin lesions** into 11 diagnostic categories, built for the **MILK10K / ISIC Challenge**. The core model is a **Dual‑Transformer** that fuses a *clinical close‑up* image, a *dermoscopic* image, and *tabular metadata* (patient info + MONET concept scores), followed by an optional **XGBoost stacking ensemble** and **test‑time augmentation (TTA)**.
 
---
 
## Table of Contents
 
- [Overview](#overview)
- [The Task](#the-task)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Model Architecture](#model-architecture)
- [Training Strategy](#training-strategy)
- [Installation](#installation)
- [How to Run](#how-to-run-end-to-end)
- [Outputs Folder](#outputs-folder)
- [Results](#results)
- [Discussion & Limitations](#discussion--limitations)
- [How to Push This Project to GitHub](#how-to-push-this-project-to-github)
- [Acknowledgements](#acknowledgements)
---
 
## Overview
 
Skin cancer diagnosis benefits from combining **two complementary views** of a lesion:
 
- **Clinical close‑up image** — how the lesion looks to the naked eye.
- **Dermoscopic image** — a magnified, polarized view of sub‑surface structures.
This project trains a single network that reads **both images at once**, plus structured **tabular features** (age, sex, and MONET dermatological concept probabilities), and predicts a probability for each of the 11 lesion classes. Because a lesion can be scored against multiple categories, this is treated as a **multi‑label** problem and optimized directly for **Macro F1 (Dice coefficient)** — the challenge's official metric.
 
---
 
## The Task
 
For each lesion identifier, produce **11 independent probability estimates**, one per diagnostic category:
 
| Code | Diagnostic category |
|------|---------------------|
| `AKIEC`   | Actinic keratosis / intraepidermal carcinoma |
| `BCC`     | Basal cell carcinoma |
| `BEN_OTH` | Other benign proliferations (incl. collision tumors) |
| `BKL`     | Benign keratinocytic lesion |
| `DF`      | Dermatofibroma |
| `INF`     | Inflammatory and infectious conditions |
| `MAL_OTH` | Other malignant proliferations (incl. collision tumors) |
| `MEL`     | Melanoma |
| `NV`      | Melanocytic nevus |
| `SCCKA`   | Squamous cell carcinoma / keratoacanthoma |
| `VASC`    | Vascular lesions and hemorrhage |
 
**Evaluation:** Macro F1 / Dice coefficient across the 11 classes. Predictions are binarized at the decision threshold for positive prediction; a sample may receive multiple positives or (before the fallback rule) none.
 
---
 
## Dataset
 
The data follows the ISIC / MILK10K format:
 
- **Images** — paired *dermoscopic* and *clinical close‑up* photos per lesion, organized by `lesion_id`.
- **Ground truth** (`data_Training_GroundTruth.csv`) — the 11‑way multi‑hot label per lesion.
- **Metadata** (`data_Training_Metadata.csv`) — image type, age (5‑year bins), sex, skin‑tone class (0 = very dark → 5 = very light), anatomical site.
- **Supplement** (`data_Training_Supplement.csv`) — **MONET** concept‑term probability scores *(Kim et al., 2024)* for 7 dermatological concept groups:
  - Ulceration / crust · Hair · Vasculature / vessels · Erythema · Pigmentation · Gel / water drop / dermoscopy liquid · Skin markings / pen ink
**Tabular feature vector (dim = 16):** `age` + `sex` + 7 clinical MONET scores + 7 dermoscopic MONET scores.
 
**Split (stratified by the dominant disease class):**
 
```
Train : Val : Test  =  80% : 10% : 10%
```
 
The split is produced by `data_setup.py` and written to `preprocessed_data/{train,val,test}_data.csv`. In the reported runs each of the val and test folds contains **524 lesions** (1,048 combined).
 
> **Note:** The raw dataset is **not** included in this repository (licensing + size). Download it from the ISIC/MILK10K challenge and point `BASE_DIR` in `config.py` to your local copy.
 
---
 
## Repository Structure
 
```
.
├── config.py                    # Central hyper-parameters, paths, class list, seed
├── data_setup.py                # Merges CSVs, resolves image paths, stratified train/val/test split
├── dataset.py                   # PyTorch Dataset, augmentations, balanced sampler
├── model.py                     # DualTransformer (ConvNeXt-S + SwinV2-S + tabular MLP)
├── train.py                     # Training loop: F1-weighted loss, MixUp, dropout, threshold tuning
├── evaluate.py                  # Inference on the TEST split (with TTA) → CSV exports
├── evaluate_val.py              # Same as above but on the VALIDATION split
├── ensemble_train.py            # Trains XGBoost stacker on extracted features + optimizes weights
├── ensemble_evaluate.py         # Inference with the ConvNeXt/Swin + XGBoost ensemble (with TTA)
├── testdata_to_leaderboard.py   # Builds the challenge submission.csv from the official test set
│
├── modelevaluation.ipynb          # Per-class metrics, confusion matrix, ROC & PR curves (base model)
├── modelevaluation_ensemble.ipynb # Base vs. ensemble comparison + per-class breakdown
├── modelevaluation_combine.ipynb  # Combined Val+Test analysis and side-by-side reporting
│
├── 01_PresentationMILK10KChallenge.pdf  # Slide deck summarizing the approach & results
│
├── preprocessed_data/           # (generated) train_data.csv / val_data.csv / test_data.csv
└── outputs/                     # (generated) weights, thresholds, prediction CSVs, figures
```
 
### What each script does
 
- **`config.py`** — Single source of truth for paths and hyper‑parameters. Set `BASE_DIR` here. Key settings: `IMAGE_SIZE = 256`, `BATCH_SIZE = 4`, `GRAD_ACCUM_STEPS = 8` (effective batch = 32), `EPOCHS = 50`, `LEARNING_RATE = 1.5e-4`, `WEIGHT_DECAY = 1e-2`, `PATIENCE = 12`, plus MixUp/dropout probabilities and the 11 class names.
- **`data_setup.py`** — Reads the three CSVs, splits rows into `clinical: close-up` vs `dermoscopic`, prefixes the MONET columns per modality, resolves the on‑disk image path for each lesion, drops lesions missing either image, and performs a **stratified** 80/10/10 split on the dominant class.
- **`dataset.py`** — `MILK10kDataset` loads both images, applies **Albumentations** augmentation (flips, `RandomRotate90`, affine ±45°/scale/translate, color jitter, coarse dropout, ImageNet normalization), encodes `sex`/`age`, assembles the 16‑D tabular vector, applies **concept dropout** and **label smoothing** in training. `get_balanced_loader` builds a `WeightedRandomSampler` using **square‑root inverse class frequencies** to counter imbalance.
- **`model.py`** — `DualTransformer`: **ConvNeXt‑Small** encodes the clinical image, **SwinV2‑Small (window16, 256px)** encodes the dermoscopic image, a small **MLP** processes the tabular vector; features are concatenated and passed to a classifier head (→ 11 logits). Uses **gradient checkpointing**, `drop_path_rate = 0.3`, and optional **modality dropout** (randomly zeroes one image branch during training).
- **`train.py`** — Training loop with **AMP mixed precision**, **gradient accumulation**, discriminative learning rates (backbones at 0.1× the head LR), `CosineAnnealingWarmRestarts` scheduling, gradient clipping, and early stopping. Loss is a custom **`F1WeightedLoss`** = weighted BCE + soft‑F1. After each epoch it **searches per‑class decision thresholds** that maximize F1 and saves `best_model.pth`, `optimal_thresholds.json`, and `training_history.csv`.
- **`evaluate.py` / `evaluate_val.py`** — Load the best checkpoint, run **3‑way TTA** (identity + horizontal/vertical flip), average probabilities, apply the tuned thresholds with an **argmax fallback** so no lesion is left with zero positives, and export ground truth, predictions, and calibrated probabilities to `outputs/`.
- **`ensemble_train.py`** — Hooks the classifier's hidden layer to **extract features**, concatenates them with the tabular vector and base probabilities, trains a **multi‑output XGBoost** classifier, then uses **Nelder‑Mead** optimization to find the best base/XGBoost blend weights and per‑class thresholds. Saves `xgboost_model.pkl` and `ensemble_config.json`.
- **`ensemble_evaluate.py`** — Runs the full **base + XGBoost** ensemble with **4‑way TTA** (adds a 90° rotation) and exports ensemble predictions/probabilities.
- **`testdata_to_leaderboard.py`** — Prepares the **official challenge test set**, runs the model, and writes a `submission.csv` with per‑class probabilities for leaderboard upload.
- **Notebooks** — Post‑hoc analysis: per‑class AUC / AP / accuracy / sensitivity / specificity / Dice / PPV / NPV, **confusion matrices**, **ROC** and **Precision‑Recall** curves, training curves, and base‑vs‑ensemble comparison plots.
---
 
## Model Architecture
 
```
   Clinical image [3×256×256]        Dermoscopic image [3×256×256]      Tabular [16]
            │                                   │                            │
      ConvNeXt‑Small                      SwinV2‑Small                    MLP (→128)
       (feature vec)                     (feature vec)                  BN · SiLU · Dropout
            │                                   │                            │
            └──────────────── Concatenate ──────────────────────────────────┘
                                        │
                          Classifier head (Linear→1024, BN, GELU, Dropout 0.5, Linear→11)
                                        │
                                 11 lesion logits
```
 
- **Feature fusion** via direct concatenation of both image embeddings and the tabular embedding.
- **Regularization:** drop‑path (0.3), dropout (0.3–0.5), modality dropout, concept dropout, label smoothing, MixUp.
- **Efficiency:** gradient checkpointing + AMP + gradient accumulation let it train on a single mid‑range GPU.
---
 
## Training Strategy
 
| Technique | Purpose |
|-----------|---------|
| **F1‑Weighted Loss** (BCE + soft‑F1) | Optimize directly for the Macro‑F1 challenge metric |
| **Square‑root inverse class weights** + `WeightedRandomSampler` | Balance heavy class imbalance (some classes < 20 samples) |
| **MixUp** (α = 0.3) | Regularize, smoother decision boundaries |
| **Modality / concept dropout** | Prevent over‑reliance on any single input branch |
| **Label smoothing** (0.02 – 0.98) | Reduce over‑confidence |
| **Per‑class threshold optimization** | Tune each class's operating point for best F1 |
| **Discriminative LRs** (0.1× on backbones) | Preserve pretrained features while adapting the head |
| **Cosine annealing w/ warm restarts** | Escape local minima during long training |
| **TTA** (flips, rotation) | Boost robustness at inference |
| **XGBoost stacking** | Recover minority‑class recall and calibrate the blend |
 
---
 
## Installation
 
```bash
# 1. Clone
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
 
# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
 
# 3. Install dependencies
pip install -r requirements.txt
```
 
A minimal `requirements.txt`:
 
```text
torch
torchvision
timm
albumentations
opencv-python
pandas
numpy
scikit-learn
scipy
xgboost
joblib
tqdm
matplotlib
seaborn
```
 
> A **CUDA‑capable GPU** is strongly recommended. Full training took roughly **28 hours (~40 epochs)** on the reported hardware.
 
---
 
## How to Run (end‑to‑end)
 
```bash
# 0. Point BASE_DIR in config.py to your local dataset folder first.
 
# 1. Build the stratified train/val/test split
python data_setup.py
 
# 2. Train the Dual-Transformer (saves best_model.pth + optimal_thresholds.json)
python train.py
 
# 3. Evaluate on the held-out splits (writes prediction CSVs to outputs/)
python evaluate_val.py
python evaluate.py
 
# 4. (Optional) Train and evaluate the XGBoost stacking ensemble
python ensemble_train.py
python ensemble_evaluate.py
 
# 5. Build the official challenge submission
python testdata_to_leaderboard.py
 
# 6. Inspect results in the notebooks
jupyter notebook modelevaluation.ipynb
```
 
---
 
## Outputs Folder
 
Everything generated during training/evaluation lands in `outputs/`:
 
| File | Produced by | Contents |
|------|-------------|----------|
| `best_model.pth` | `train.py` | Best model weights (by val Macro‑F1) |
| `optimal_thresholds.json` | `train.py` | Per‑class decision thresholds |
| `training_history.csv` | `train.py` | Train/val loss & Macro‑F1 per epoch |
| `test_ground_truth.csv` / `test_predictions.csv` / `test_probabilities.csv` | `evaluate.py` | Test‑split labels, binary predictions, calibrated probabilities |
| `val_ground_truth.csv` / `val_predictions.csv` / `val_probabilities.csv` | `evaluate_val.py` | Same for the validation split |
| `xgboost_model.pkl` | `ensemble_train.py` | Trained XGBoost stacker |
| `ensemble_config.json` | `ensemble_train.py` | Blend weights + ensemble thresholds |
| `test_predictions_ensemble.csv` / `test_probabilities_ensemble.csv` | `ensemble_evaluate.py` | Ensemble outputs |
| `submission.csv` | `testdata_to_leaderboard.py` | Leaderboard submission |
 
The notebooks additionally render **confusion matrices, ROC curves, Precision‑Recall curves, and training curves** — you can save these as PNGs (e.g. `outputs/figures/`) and reference them in this README.
 
---
 
## Results
 
All metrics below are **macro‑averaged across the 11 classes** on internal held‑out splits (each fold ≈ 524 lesions).
 
### Base Dual‑Transformer (ConvNeXt‑S + SwinV2‑S) + TTA
 
| Split | AUC | Avg. Precision | Accuracy | Sensitivity | Specificity | **Dice (Macro F1)** | PPV | Balanced Acc. |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Validation** (10%) | 0.883 | 0.599 | 0.889 | 0.671 | 0.895 | **0.577** | 0.538 | 0.621 |
| **Test** (10%)       | 0.834 | 0.569 | 0.873 | 0.610 | 0.880 | **0.524** | 0.525 | 0.520 |
| **Combined** (20%)   | 0.859 | 0.578 | 0.881 | 0.641 | 0.888 | **0.550** | 0.522 | 0.572 |
 
### Per‑class Dice / F1 (Combined Val + Test)
 
| Class | AUC | Sensitivity | **Dice** | Support signal |
|-------|:---:|:---:|:---:|:--|
| `BCC`     | 0.958 | 0.948 | **0.901** | strong, many samples |
| `NV`      | 0.965 | 0.758 | **0.785** | strong |
| `VASC`    | 0.998 | 0.889 | **0.800** | strong despite few samples |
| `DF`      | 0.986 | 0.900 | **0.692** | good |
| `SCCKA`   | 0.955 | 0.726 | **0.687** | good |
| `AKIEC`   | 0.939 | 0.689 | **0.538** | moderate |
| `MEL`     | 0.899 | 0.789 | **0.534** | moderate |
| `BKL`     | 0.863 | 0.633 | **0.531** | moderate |
| `BEN_OTH` | 0.838 | 0.222 | **0.333** | weak, rare |
| `INF`     | 0.944 | 0.500 | **0.244** | weak, rare |
| `MAL_OTH` | 0.103 | 0.000 | **0.000** | extreme scarcity (≈1 sample) |
 
### Base vs. XGBoost Ensemble (Test split)
 
| Metric | Base model | Ensemble (+XGBoost) | Δ |
|--------|:---:|:---:|:---:|
| Balanced Accuracy | 0.325 | **0.391** | **+0.066** |
| Overall Accuracy  | 0.573 | **0.647** | **+0.074** |
| Average Precision | 0.569 | **0.580** | +0.011 |
| Macro AUC         | 0.834 | 0.835 | +0.002 |
| Avg. Recall (Sensitivity) | 0.610 | 0.546 | −0.064 |
| Macro F1‑Score    | 0.524 | 0.500 | −0.024 |
 
> **Interpretation:** The XGBoost stacker **raises balanced/overall accuracy** (it disambiguates dominant classes better) but **trades a little Macro‑F1/recall** on the rarest classes. Depending on whether you optimize for the challenge's Macro‑F1 or for overall accuracy, either the base or the ensemble may be preferable.
 
### Challenge leaderboard (official test set)
 
On the official MILK10K held‑out test set the Dual‑Transformer reached a **Dice coefficient of ≈ 0.457**. For context, the top‑scoring challenge entries (Dice ≈ 0.7) typically relied on **additional external data** and **substantially larger compute budgets**.
 
---
 
## Discussion & Limitations
 
**Strengths**
- Best average recall and accuracy came from the **Dual‑Transformer** design (both image modalities + metadata).
- The **F1‑weighted loss + threshold tuning + balanced sampling** stack meaningfully lifts minority‑class recall versus a plain cross‑entropy baseline (Model 1: ResNet50 + CE) and focal‑loss variants (Model 1+ / Model 2: EfficientNet‑B2).
**Limitations**
- **Severe class imbalance** — some classes have fewer than ~20 samples; `MAL_OTH` is effectively unlearnable at this sample size (Dice = 0).
- **Compute bound** ~28 h training on a single GPU capped the image resolution and ensemble size.
- **No external data** competitive leaderboard scores generally require extra datasets and heavier resources.
---

## Acknowledgements
 
- **ISIC / MILK10K Challenge** dataset and task definition.
- **MONET** concept framework Kim et al., 2024.
- Backbones from **`timm`**: ConvNeXt‑Small and SwinV2‑Small.
- Built with **PyTorch**, **Albumentations**, **scikit‑learn**, and **XGBoost**.
 

