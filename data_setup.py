import pandas as pd
import numpy as np
import random
import torch
from sklearn.model_selection import train_test_split
from config import *

pd.set_option("future.no_silent_downcasting", True)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    set_seed(SEED)
    print("Processing data split...")
    
    gt_df = pd.read_csv(GT_CSV)
    meta_df = pd.read_csv(META_CSV)
    supp_df = pd.read_csv(SUPP_CSV)

    meta_supp_df = meta_df.merge(supp_df, on="isic_id", how="left")

    clinical_df = meta_supp_df[meta_supp_df["image_type"] == "clinical: close-up"].copy()
    dermoscopic_df = meta_supp_df[meta_supp_df["image_type"] == "dermoscopic"].copy()

    clinical_df = clinical_df.rename(columns={"isic_id": "clinical_isic_id"})
    dermoscopic_df = dermoscopic_df.rename(columns={"isic_id": "dermoscopic_isic_id"})

    clinical_monet = [c for c in clinical_df.columns if c.startswith("MONET_")]
    dermoscopic_monet = [c for c in dermoscopic_df.columns if c.startswith("MONET_")]
    
    clinical_df = clinical_df.rename(columns={c: f"clinical_{c}" for c in clinical_monet})
    dermoscopic_df = dermoscopic_df.rename(columns={c: f"dermoscopic_{c}" for c in dermoscopic_monet})

    processed_df = gt_df.copy()
    
    patient_cols = ["lesion_id", "age_approx", "sex", "skin_tone_class", "site"]
    clin_merge_cols = patient_cols + ["clinical_isic_id"] + [f"clinical_{c}" for c in clinical_monet]
    derm_merge_cols = ["lesion_id", "dermoscopic_isic_id"] + [f"dermoscopic_{c}" for c in dermoscopic_monet]

    processed_df = processed_df.merge(clinical_df[clin_merge_cols], on="lesion_id", how="left")
    processed_df = processed_df.merge(dermoscopic_df[derm_merge_cols], on="lesion_id", how="left")

    clinical_paths, dermoscopic_paths = [], []
    for _, row in processed_df.iterrows():
        lesion_id = str(row["lesion_id"])
        clin_id = str(row["clinical_isic_id"])
        derm_id = str(row["dermoscopic_isic_id"])

        clin_path = IMAGE_DIR / lesion_id / f"{clin_id}.jpg"
        derm_path = IMAGE_DIR / lesion_id / f"{derm_id}.jpg"

        clinical_paths.append(str(clin_path) if clin_path.exists() else None)
        dermoscopic_paths.append(str(derm_path) if derm_path.exists() else None)

    processed_df["clinical_image_path"] = clinical_paths
    processed_df["dermoscopic_image_path"] = dermoscopic_paths

    processed_df = processed_df.dropna(subset=["clinical_image_path", "dermoscopic_image_path"])
    processed_df["stratify_label"] = processed_df[CLASSES].idxmax(axis=1)

    train_df, temp_df = train_test_split(
        processed_df, test_size=0.20, random_state=SEED, stratify=processed_df["stratify_label"]
    )

    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["stratify_label"]
    )

    train_df = train_df.drop(columns=["stratify_label"])
    val_df = val_df.drop(columns=["stratify_label"])
    test_df = test_df.drop(columns=["stratify_label"])

    train_df.to_csv(PREPROCESSED_DIR / "train_data.csv", index=False)
    val_df.to_csv(PREPROCESSED_DIR / "val_data.csv", index=False)
    test_df.to_csv(PREPROCESSED_DIR / "test_data.csv", index=False)

    print("Data split complete.")

if __name__ == "__main__":
    main()