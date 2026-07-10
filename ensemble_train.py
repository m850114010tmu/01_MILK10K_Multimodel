import torch
import numpy as np
import pandas as pd
import joblib
import json
import random
from pathlib import Path
from tqdm import tqdm
from scipy.optimize import minimize
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.multioutput import MultiOutputClassifier
import xgboost as xgb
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

def extract_features_and_probs(model, loader, device):
    model.eval()
    all_features, all_tabular, all_probs, all_targets = [], [], [], []
    
    activation = {}
    def get_activation(name):
        def hook(model, input, output):
            activation[name] = output.detach()
        return hook
    
    # Lấy Features từ mạng cỡ lớn
    hook_handle = model.classifier[0].register_forward_hook(get_activation("hidden_features"))
    
    with torch.no_grad():
        for clin_img, derm_img, tabular, targets in tqdm(loader, desc="Extracting"):
            clin_img, derm_img, tabular = clin_img.to(device), derm_img.to(device), tabular.to(device)
            
            with torch.amp.autocast("cuda"):
                logits = model(clin_img, derm_img, tabular)
                probs = torch.sigmoid(logits)
                
            features = activation["hidden_features"]
            
            all_features.append(features.cpu().numpy())
            all_tabular.append(tabular.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_targets.append(targets.numpy())
            
    hook_handle.remove()
    
    xgb_input = np.concatenate([np.vstack(all_features), np.vstack(all_tabular), np.vstack(all_probs)], axis=1)
    return xgb_input, np.vstack(all_targets), np.vstack(all_probs)

def optimize_weights_and_thresholds(base_probs, xgb_probs, true_labels):
    def objective(weights):
        w = np.abs(weights)
        w = w / (w.sum() + 1e-7)
        ensemble_prob = w[0] * base_probs + w[1] * xgb_probs
        
        preds_list = []
        for i in range(NUM_CLASSES):
            precisions, recalls, threshs = precision_recall_curve(true_labels[:, i], ensemble_prob[:, i])
            f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
            best_f1 = np.max(f1_scores) if len(f1_scores) > 0 else 0.0
            preds_list.append(best_f1)
            
        return -np.mean(preds_list)

    x0 = [0.6, 0.4]
    result = minimize(objective, x0, method="Nelder-Mead", options={"maxiter": 300})
    
    opt_weights = np.abs(result.x)
    opt_weights = opt_weights / opt_weights.sum()
    
    final_ensemble_prob = opt_weights[0] * base_probs + opt_weights[1] * xgb_probs
    opt_thresholds = []
    
    for i in range(NUM_CLASSES):
        precisions, recalls, threshs = precision_recall_curve(true_labels[:, i], final_ensemble_prob[:, i])
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        if len(f1_scores) > 0 and np.max(f1_scores) > 0:
            best_idx = np.argmax(f1_scores)
            best_t = threshs[best_idx] if best_idx < len(threshs) else threshs[-1]
        else:
            best_t = 0.05
        opt_thresholds.append(float(best_t))
    
    print(f"Optimal Weights - Transformer: {opt_weights[0]:.3f}, XGBoost: {opt_weights[1]:.3f}")
    return opt_weights, opt_thresholds

def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_df = pd.read_csv(PREPROCESSED_DIR / "train_data.csv")
    val_df = pd.read_csv(PREPROCESSED_DIR / "val_data.csv")
    
    train_loader = DataLoader(MILK10kDataset(train_df, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    val_loader = DataLoader(MILK10kDataset(val_df, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    tabular_dim = train_loader.dataset[0][2].shape[0]
    model = DualTransformer(num_classes=NUM_CLASSES, tabular_dim=tabular_dim).to(device)
    model.load_state_dict(torch.load(OUTPUT_DIR / "best_model.pth", map_location=device, weights_only=True))
    
    print("Extracting Train Features...")
    x_train, y_train, _ = extract_features_and_probs(model, train_loader, device)
    
    print("Extracting Val Features...")
    x_val, y_val, base_val_probs = extract_features_and_probs(model, val_loader, device)
    
    print("Training XGBoost Classifier...")
    base_xgb = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.03, tree_method="hist", n_jobs=4, random_state=SEED)
    clf = MultiOutputClassifier(base_xgb)
    clf.fit(x_train, y_train)
    
    joblib.dump(clf, OUTPUT_DIR / "xgboost_model.pkl")
    
    xgb_val_probs = np.stack([p[:, 1] for p in clf.predict_proba(x_val)], axis=1)
    weights, thresholds = optimize_weights_and_thresholds(base_val_probs, xgb_val_probs, y_val)
    
    with open(OUTPUT_DIR / "ensemble_config.json", "w") as f:
        json.dump({"weights": weights.tolist(), "thresholds": thresholds}, f)
        
    print("Ensemble learning complete.")

if __name__ == "__main__":
    main()