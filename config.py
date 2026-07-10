import os
from pathlib import Path

BASE_DIR = Path(r"datapath")
DATASET_DIR = BASE_DIR / "dataset"
IMAGE_DIR = DATASET_DIR / "data_Training_Input"
PREPROCESSED_DIR = BASE_DIR / "preprocessed_data"
OUTPUT_DIR = BASE_DIR / "outputs"

PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GT_CSV = DATASET_DIR / "data_Training_GroundTruth.csv"
META_CSV = DATASET_DIR / "data_Training_Metadata.csv"
SUPP_CSV = DATASET_DIR / "data_Training_Supplement.csv"

# Setup image size for Swin-V2
IMAGE_SIZE = 256
#setup
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8  
EPOCHS = 50
LEARNING_RATE = 1.5e-4
WEIGHT_DECAY = 1e-2
PATIENCE = 12

MIXUP_ALPHA = 0.3
MODALITY_DROPOUT_PROB = 0.15
CONCEPT_DROPOUT_PROB = 0.15

CLASSES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", 
    "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"
]
NUM_CLASSES = len(CLASSES)
SEED = 42