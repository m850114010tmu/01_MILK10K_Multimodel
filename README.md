# MILK10K Challenge — Multimodal Skin Lesion Classification

A deep learning pipeline for the **ISIC MILK10K Challenge**: multi-class classification of skin lesions using a **Dual-Transformer** architecture that fuses clinical images, dermoscopic images, and tabular metadata. An optional **XGBoost stacking ensemble** is provided on top of the base model.

---

## Overview

The task is a **multi-label / multi-class** classification problem over 11 skin lesion categories. Each lesion is described by three modalities:

- **Clinical image** (close-up photograph) → `[3, 256, 256]`
- **Dermoscopic image** → `[3, 256, 256]`
- **Tabular data** → 16 features (age, sex, and MONET concept scores for both image types)

The model extracts visual features from each image with a dedicated backbone, processes the tabular data with an MLP, concatenates all three feature streams, and classifies through a final head.

### Classes (11)

```
AKIEC, BCC, BEN_OTH, BKL, DF, INF, MAL_OTH, MEL, NV, SCCKA, VASC
```

---

## Architecture

**`DualTransformer`** (see `model.py`):

| Component | Backbone / Layer | Notes |
|---|---|---|
| Clinical image branch | `convnext_small` (timm, pretrained) | drop_path 0.3, gradient checkpointing |
| Dermoscopic image branch | `swinv2_small_window16_256` (timm, pretrained) | drop_path 0.3, gradient checkpointing |
| Tabular branch | MLP → 128d (Linear + BatchNorm + SiLU + Dropout) | |
| Fusion | Direct concatenation of the three feature streams | |
| Classifier | Linear → 1024 (GELU, Dropout 0.5) → Linear → 11 | |

The forward pass supports **modality dropout** (randomly zeroing one image branch during training) to encourage robustness when a modality is missing or noisy.

---

## Training strategy

Key techniques used in `train.py` and `dataset.py`:

- **F1-Weighted Loss** — combines `BCEWithLogits` (with per-class positive weights) and a differentiable **soft-F1** term to directly optimize the macro-F1 objective.
- **Class-balanced sampling** — `WeightedRandomSampler` with square-root inverse-frequency weights to handle the heavy class imbalance (some classes have <20 samples).
- **Discriminative learning rates** — backbones train at 0.1× the base LR; tabular MLP and classifier train at the full LR.
- **Augmentation** — flips, rotations, affine, color jitter, coarse dropout (Albumentations).
- **Regularization** — MixUp (α=0.3), modality dropout, concept dropout, label smoothing.
- **Optimizer / scheduler** — AdamW + `CosineAnnealingWarmRestarts`.
- **Mixed precision** + gradient accumulation (effective batch size = `BATCH_SIZE × GRAD_ACCUM_STEPS`).
- **Per-class threshold optimization** — thresholds are tuned per class on the validation set to maximize F1, then saved to `optimal_thresholds.json`.
- **Early stopping** on validation macro-F1.

### Default hyperparameters (`config.py`)

| Parameter | Value |
|---|---|
| Image size | 256 |
| Batch size | 4 |
| Grad accumulation steps | 8 |
| Epochs | 50 |
| Learning rate | 1.5e-4 |
| Weight decay | 1e-2 |
| Patience (early stop) | 12 |
| MixUp α | 0.3 |
| Modality dropout prob | 0.15 |
| Concept dropout prob | 0.15 |
| Seed | 42 |

---

## Ensemble (optional)

`ensemble_train.py` / `ensemble_evaluate.py` add a **stacking layer**:

1. Extract hidden features (from the classifier's first layer), tabular data, and base-model probabilities.
2. Train a **MultiOutput XGBoost** classifier on those stacked features.
3. Optimize the **blend weights** (Transformer vs. XGBoost) and per-class thresholds with Nelder-Mead against the validation set.
4. At inference, blend both models' probabilities with TTA (test-time augmentation via flips and rotations).

---

## Project structure

```
.
├── output                     # selected model and val/test csv
├── output                     # selected model and val/test csv
├── preprocessed data          # train/val split
├── data_setup.py              # Merge metadata + supplement, build train/val/test splits (80/10/10, stratified)
├── dataset.py                 # MILK10kDataset, augmentations, balanced loader
├── model.py                   # DualTransformer (ConvNeXt-S + SwinV2-S + tabular MLP)
├── train.py                   # Training loop, F1-weighted loss, threshold tuning
├── evaluate.py                # Test-set inference with TTA (base model)
├── evaluate_val.py            # Validation-set inference with TTA (base model)
├── ensemble_train.py          # Train XGBoost stacking + optimize blend weights
├── ensemble_evaluate.py       # Ensemble inference on test set
├── testdata_to_leaderboard.py # Generate challenge submission CSV
├── modelevaluation.ipynb          # Metrics / analysis notebooks
├── modelevaluation_combine.ipynb
├── modelevaluation_ensemble.ipynb
└── 01_PresentationMILK10KChallenge.pdf
```

---

## Data layout

Set `BASE_DIR` in `config.py` (and in `testdata_to_leaderboard.py`) to your data root. The expected structure:

```
<BASE_DIR>/
├── dataset/
│   ├── data_Training_Input/          # image folders per lesion_id
│   ├── data_Training_GroundTruth.csv
│   ├── data_Training_Metadata.csv
│   ├── data_Training_Supplement.csv
│   ├── data_Test_Input/
│   └── data_Test_Metadata.csv
├── preprocessed_data/                # created by data_setup.py
└── outputs/                          # model weights, thresholds, predictions
```

Each modality is matched by `lesion_id`; only lesions that have **both** a clinical and a dermoscopic image are kept.

---

## Usage

### 1. Install dependencies

```bash
pip install torch torchvision timm albumentations opencv-python \
            pandas numpy scikit-learn xgboost joblib scipy tqdm
```

### 2. Build the data splits

```bash
python data_setup.py
```

### 3. Train the base model

```bash
python train.py
```
Outputs: `best_model.pth`, `optimal_thresholds.json`, `training_history.csv`.

### 4. Evaluate

```bash
python evaluate.py        # test set
python evaluate_val.py    # validation set
```

### 5. (Optional) Train + evaluate the ensemble

```bash
python ensemble_train.py
python ensemble_evaluate.py
```

### 6. Generate a challenge submission

```bash
python testdata_to_leaderboard.py
```
Produces `outputs/submission.csv` with per-class probabilities per `lesion_id`.

---

## Results & notes

From the project analysis:

- The **dual-transformer + large input + metadata** setup achieved the best average recall and accuracy metrics.
- Best Dice coefficient reached ≈ **0.457**; training took roughly **28 hours for 40 epochs**.
- **Main limitations:** severe class imbalance (some classes have <20 samples) and GPU constraints. Top leaderboard scores typically rely on additional data and elite compute.

---

## Acknowledgements

Built on the **ISIC MILK10K Challenge** dataset. Backbones (`convnext_small`, `swinv2_small_window16_256`) are provided by the [`timm`](https://github.com/huggingface/pytorch-image-models) library. Tabular concept features use MONET scores from the challenge supplement.
