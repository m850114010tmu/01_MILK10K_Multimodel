import torch
import pandas as pd
import numpy as np
import random
import json
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import *
from dataset import MILK10kDataset
from model import DualTransformer

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating Base Model on: {device}")
    
    test_df = pd.read_csv(PREPROCESSED_DIR / "test_data.csv")
    test_dataset = MILK10kDataset(test_df, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    tabular_dim = test_dataset[0][2].shape[0]
    model = DualTransformer(num_classes=NUM_CLASSES, tabular_dim=tabular_dim).to(device)
    model.load_state_dict(torch.load(OUTPUT_DIR / "best_model.pth", map_location=device, weights_only=True))
    model.eval()
    
    # Nạp Ngưỡng Tối Ưu
    try:
        with open(OUTPUT_DIR / "optimal_thresholds.json", "r") as f:
            opt_thresholds = np.array(json.load(f)["thresholds"])
        print(f"Loaded Optimal Thresholds: {np.round(opt_thresholds, 3)}")
    except FileNotFoundError:
        opt_thresholds = np.full(NUM_CLASSES, 0.5)
        print("Can not find optimal_thresholds.json. Use constant threshold 0.5.")
    

    tta_transforms = [
        lambda cl, de: (cl, de),
        lambda cl, de: (torch.flip(cl, dims=[-1]), torch.flip(de, dims=[-1])),
        lambda cl, de: (torch.flip(cl, dims=[-2]), torch.flip(de, dims=[-2])),
    ]
    
    all_probs = []
    
    for clin_img, derm_img, tabular, _ in tqdm(test_loader, desc="Evaluating Test Set (TTA)"):
        clin_img, derm_img, tabular = clin_img.to(device), derm_img.to(device), tabular.to(device)
        
        batch_probs = []
        for tta_func in tta_transforms:
            c_aug, d_aug = tta_func(clin_img, derm_img)
            with torch.amp.autocast("cuda"):
                logits = model(c_aug, d_aug, tabular, apply_modality_dropout=False)
                probs = torch.sigmoid(logits)
            batch_probs.append(probs.cpu().numpy())
            
        all_probs.append(np.mean(batch_probs, axis=0))
        
    all_probs = np.vstack(all_probs)
    

    all_preds = (all_probs >= opt_thresholds).astype(int)
    
    for i in range(len(all_preds)):
        if all_preds[i].sum() == 0:
            calibrated_for_argmax = all_probs[i] / (opt_thresholds + 1e-7)
            all_preds[i, np.argmax(calibrated_for_argmax)] = 1
            
    y_true = test_df[CLASSES].values
    
    pd.DataFrame(y_true, columns=CLASSES).to_csv(OUTPUT_DIR / "test_ground_truth.csv", index=False)
    pd.DataFrame(all_preds, columns=CLASSES).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    
    calibrated_probs = all_probs / (opt_thresholds + 1e-7)
    pd.DataFrame(calibrated_probs, columns=CLASSES).to_csv(OUTPUT_DIR / "test_probabilities.csv", index=False)
    
    print("Data exported to outputs folder.")

if __name__ == "__main__":
    main()