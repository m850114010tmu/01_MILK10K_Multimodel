import os
import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from model import DualTransformer

BASE_DIR = Path(r"datapath")
TEST_IMAGE_DIR = BASE_DIR / "dataset" / "data_Test_Input"
TEST_META_CSV = BASE_DIR / "dataset" / "data_Test_Metadata.csv"
OUTPUT_CSV = BASE_DIR / "outputs" / "submission.csv"

IMAGE_SIZE = 256
BATCH_SIZE = 8
NUM_CLASSES = 11
TABULAR_DIM = 16 

SUBMISSION_CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]

class ISICSubmissionDataset(Dataset):
    def __init__(self, df):
        self.data = df.reset_index(drop=True)
        self.transform = A.Compose([
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        lesion_id = str(row["lesion_id"])

        clin_path = str(TEST_IMAGE_DIR / lesion_id / f"{row['clinical_isic_id']}.jpg")
        derm_path = str(TEST_IMAGE_DIR / lesion_id / f"{row['dermoscopic_isic_id']}.jpg")

        clin_img = cv2.cvtColor(cv2.imread(clin_path), cv2.COLOR_BGR2RGB)
        derm_img = cv2.cvtColor(cv2.imread(derm_path), cv2.COLOR_BGR2RGB)

        clin_img = self.transform(image=clin_img)["image"]
        derm_img = self.transform(image=derm_img)["image"]

        sex_val = 0.0 if row.get("sex") == "male" else (1.0 if row.get("sex") == "female" else 0.5)
        age_val = float(row.get("age_approx", 50.0)) / 100.0
        meta_values = np.array([age_val, sex_val], dtype=np.float32)

        monet_cols = [c for c in row.index if "MONET_" in c]
        if len(monet_cols) == 14:
            monet_values = row[monet_cols].fillna(0.0).values.astype(np.float32)
        else:
            monet_values = np.zeros(14, dtype=np.float32)

        tabular_data = np.concatenate([meta_values, monet_values])
        tabular_tensor = torch.tensor(tabular_data, dtype=torch.float32)

        return lesion_id, clin_img, derm_img, tabular_tensor

def prepare_test_dataframe():
    meta_df = pd.read_csv(TEST_META_CSV)
    
    clinical_df = meta_df[meta_df["image_type"] == "clinical: close-up"].copy()
    dermoscopic_df = meta_df[meta_df["image_type"] == "dermoscopic"].copy()
    
    clinical_df = clinical_df.rename(columns={"isic_id": "clinical_isic_id"})
    dermoscopic_df = dermoscopic_df.rename(columns={"isic_id": "dermoscopic_isic_id"})
    
    clin_monet = [c for c in clinical_df.columns if c.startswith("MONET_")]
    derm_monet = [c for c in dermoscopic_df.columns if c.startswith("MONET_")]
    clinical_df = clinical_df.rename(columns={c: f"clinical_{c}" for c in clin_monet})
    dermoscopic_df = dermoscopic_df.rename(columns={c: f"dermoscopic_{c}" for c in derm_monet})
    
    patient_cols = ["lesion_id", "age_approx", "sex"]
    clin_cols = patient_cols + ["clinical_isic_id"] + [f"clinical_{c}" for c in clin_monet]
    derm_cols = ["lesion_id", "dermoscopic_isic_id"] + [f"dermoscopic_{c}" for c in derm_monet]
    
    test_df = pd.DataFrame({"lesion_id": meta_df["lesion_id"].unique()})
    test_df = test_df.merge(clinical_df[clin_cols], on="lesion_id", how="inner")
    test_df = test_df.merge(dermoscopic_df[derm_cols], on="lesion_id", how="inner")
    
    return test_df

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using: {device}")
    
    test_df = prepare_test_dataframe()
    dataset = ISICSubmissionDataset(test_df)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    model = DualTransformer(num_classes=NUM_CLASSES, tabular_dim=TABULAR_DIM).to(device)
    model.load_state_dict(torch.load(BASE_DIR / "outputs" / "best_model.pth", map_location=device, weights_only=True))
    model.eval()
    
    all_lesions = []
    all_probs = []
    
    for lesion_ids, clin_img, derm_img, tabular in loader:
        clin_img = clin_img.to(device)
        derm_img = derm_img.to(device)
        tabular = tabular.to(device)
        
        with torch.amp.autocast("cuda"):
            logits = model(clin_img, derm_img, tabular, apply_modality_dropout=False)
            probs = torch.sigmoid(logits)
            
        all_lesions.extend(lesion_ids)
        all_probs.append(probs.cpu().numpy())
        
    all_probs = np.vstack(all_probs)
    
    submission_df = pd.DataFrame(all_probs, columns=SUBMISSION_CLASSES)
    submission_df.insert(0, "lesion_id", all_lesions)
    
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(OUTPUT_CSV, index=False, float_format="%.6f")
    print(f"Saved in: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()