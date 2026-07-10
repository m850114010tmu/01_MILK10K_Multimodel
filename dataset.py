import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import *

pd.set_option("future.no_silent_downcasting", True)

class MILK10kDataset(Dataset):
    def __init__(self, df, is_train=True):
        self.data = df.reset_index(drop=True)
        self.is_train = is_train
        
        self.data["sex"] = self.data["sex"].map({"male": 0.0, "female": 1.0}).fillna(0.5).infer_objects(copy=False)
        self.data["age_approx"] = self.data["age_approx"].fillna(50.0).infer_objects(copy=False) / 100.0
        
        self.clin_monet_cols = [c for c in self.data.columns if c.startswith("clinical_MONET_")]
        self.derm_monet_cols = [c for c in self.data.columns if c.startswith("dermoscopic_MONET_")]
        
        if self.is_train:
            self.transform = A.Compose([
                A.Resize(IMAGE_SIZE, IMAGE_SIZE),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(scale=(0.85, 1.15), translate_percent=(-0.1, 0.1), rotate=(-45, 45), p=0.6),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                A.CoarseDropout(num_holes_range=(1, 5), hole_height_range=(16, 32), hole_width_range=(16, 32), fill=0, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(IMAGE_SIZE, IMAGE_SIZE),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        clin_img = cv2.cvtColor(cv2.imread(row["clinical_image_path"]), cv2.COLOR_BGR2RGB)
        derm_img = cv2.cvtColor(cv2.imread(row["dermoscopic_image_path"]), cv2.COLOR_BGR2RGB)

        clin_img = self.transform(image=clin_img)["image"]
        derm_img = self.transform(image=derm_img)["image"]

        meta_values = row[["age_approx", "sex"]].values.astype(np.float32)
        clin_monet = row[self.clin_monet_cols].fillna(0.0).infer_objects(copy=False).values.astype(np.float32)
        derm_monet = row[self.derm_monet_cols].fillna(0.0).infer_objects(copy=False).values.astype(np.float32)

        tabular_data = np.concatenate([meta_values, clin_monet, derm_monet])
        
        if self.is_train and np.random.rand() < CONCEPT_DROPOUT_PROB:
            tabular_data[2:] = 0.0

        tabular_tensor = torch.tensor(tabular_data, dtype=torch.float32)
        labels = row[CLASSES].values.astype(np.float32)
        
        # Label Smoothing
        if self.is_train:
            labels = np.clip(labels, 0.02, 0.98)
            
        label_tensor = torch.tensor(labels, dtype=torch.float32)
        return clin_img, derm_img, tabular_tensor, label_tensor

def get_balanced_loader(df, batch_size):
    dataset = MILK10kDataset(df, is_train=True)
    labels = df[CLASSES].values
    class_counts = labels.sum(axis=0)
    
    # Square-root
    class_weights = 1.0 / (np.sqrt(class_counts) + 1e-5)
    
    sample_weights = []
    for row in labels:
        active_classes = np.where(row > 0)[0]
        weight = np.max([class_weights[c] for c in active_classes]) if len(active_classes) > 0 else 1e-5
        sample_weights.append(weight)
        
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights), 
        num_samples=len(sample_weights), 
        replacement=True
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True)