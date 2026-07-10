import torch
import numpy as np
import pandas as pd
import joblib
import json
import random
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

from config import *
from dataset import MILK10kDataset
from model import DualTransformer

pd.set_option("future.no_silent_downcasting", True)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    test_df = pd.read_csv(PREPROCESSED_DIR / "test_data.csv")
    test_loader = DataLoader(MILK10kDataset(test_df, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    tabular_dim = test_loader.dataset[0][2].shape[0]
    base_model = DualTransformer(num_classes=NUM_CLASSES, tabular_dim=tabular_dim).to(device)
    base_model.load_state_dict(torch.load(OUTPUT_DIR / "best_model.pth", map_location=device, weights_only=True))
    base_model.eval()
    
    xgb_model = joblib.load(OUTPUT_DIR / "xgboost_model.pkl")
    with open(OUTPUT_DIR / "ensemble_config.json", "r") as f:
        config_data = json.load(f)
        weights = np.array(config_data["weights"])
        opt_thresholds = np.array(config_data["thresholds"])
        
    tta_transforms = [
        lambda cl, de: (cl, de),
        lambda cl, de: (torch.flip(cl, dims=[-1]), torch.flip(de, dims=[-1])),
        lambda cl, de: (torch.flip(cl, dims=[-2]), torch.flip(de, dims=[-2])),
        lambda cl, de: (torch.rot90(cl, 1, dims=[-2, -1]), torch.rot90(de, 1, dims=[-2, -1]))
    ]
    
    activation = {}
    def get_activation(name):
        def hook(model, input, output):
            activation[name] = output.detach()
        return hook
    hook_handle = base_model.classifier[0].register_forward_hook(get_activation("hidden_features"))
    
    all_ensemble_probs = []
    
    for clin_img, derm_img, tabular, _ in tqdm(test_loader, desc="Evaluating Ensemble (TTA)"):
        clin_img, derm_img, tabular = clin_img.to(device), derm_img.to(device), tabular.to(device)
        
        batch_probs = []
        for tta_func in tta_transforms:
            c_aug, d_aug = tta_func(clin_img, derm_img)
            
            # Use torch.no_grad() to disable gradient tracking during evaluation
            with torch.no_grad():
                with torch.amp.autocast("cuda"):
                    logits = base_model(c_aug, d_aug, tabular)
                    # Add .detach() before calling .cpu().numpy()
                    base_probs = torch.sigmoid(logits).detach().cpu().numpy()
                
            features = activation["hidden_features"].cpu().numpy()
            tab_np = tabular.cpu().numpy()
            
            xgb_input = np.concatenate([features, tab_np, base_probs], axis=1)
            xgb_probs = np.stack([p[:, 1] for p in xgb_model.predict_proba(xgb_input)], axis=1)
            
            ensemble_probs = weights[0] * base_probs + weights[1] * xgb_probs
            batch_probs.append(ensemble_probs)
            
        all_ensemble_probs.append(np.mean(batch_probs, axis=0))
        
    hook_handle.remove()
    
    all_ensemble_probs = np.vstack(all_ensemble_probs)
    all_preds = (all_ensemble_probs >= opt_thresholds).astype(int)
    
    for i in range(len(all_preds)):
        if all_preds[i].sum() == 0:
            all_preds[i, np.argmax(all_ensemble_probs[i])] = 1
            
    pd.DataFrame(all_preds, columns=CLASSES).to_csv(OUTPUT_DIR / "test_predictions_ensemble.csv", index=False)
    calibrated_probs = all_ensemble_probs / (opt_thresholds + 1e-5)
    pd.DataFrame(calibrated_probs, columns=CLASSES).to_csv(OUTPUT_DIR / "test_probabilities_ensemble.csv", index=False)
    print("Export Complete.")

if __name__ == "__main__":
    main()