import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import random
import json
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm
from config import *
from dataset import MILK10kDataset, get_balanced_loader
from model import DualTransformer

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def mixup_data(clin, derm, tab, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index = torch.randperm(clin.size(0)).cuda()
    return lam * clin + (1 - lam) * clin[index, :], lam * derm + (1 - lam) * derm[index, :], lam * tab + (1 - lam) * tab[index, :], lam * y + (1 - lam) * y[index, :]

class F1WeightedLoss(nn.Module):
    """Mô phỏng cơ chế F1-Weighted của Rohan Iyer"""
    def __init__(self, pos_weights):
        super().__init__()
        self.register_buffer('pos_weights', pos_weights)

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=self.pos_weights)
        
        probs = torch.sigmoid(logits)
        tp = (probs * targets).sum(dim=0)
        fp = (probs * (1 - targets)).sum(dim=0)
        fn = ((1 - probs) * targets).sum(dim=0)
        
        soft_f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)
        soft_f1_loss = 1.0 - soft_f1.mean()
        
        return bce.mean() + soft_f1_loss

def optimize_thresholds(y_true, y_prob):
    thresholds = []
    for i in range(NUM_CLASSES):
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.02, 0.95, 0.02):
            preds = (y_prob[:, i] >= t).astype(int)
            score = f1_score(y_true[:, i], preds, zero_division=0)
            if score > best_f1:
                best_f1, best_t = score, t
        thresholds.append(float(best_t) if best_f1 > 0 else 0.05)
    return thresholds

def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    
    for i, (clin_img, derm_img, tabular, targets) in enumerate(tqdm(loader, desc="Training")):
        clin_img, derm_img, tabular, targets = clin_img.to(device), derm_img.to(device), tabular.to(device), targets.to(device)
        
        if np.random.rand() < 0.5:
            clin_img, derm_img, tabular, targets = mixup_data(clin_img, derm_img, tabular, targets, alpha=MIXUP_ALPHA)
            
        with torch.amp.autocast("cuda"):
            logits = model(clin_img, derm_img, tabular, apply_modality_dropout=True)
            loss = criterion(logits, targets) / GRAD_ACCUM_STEPS
            
        scaler.scale(loss).backward()
        
        if (i + 1) % GRAD_ACCUM_STEPS == 0 or (i + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
        total_loss += loss.item() * GRAD_ACCUM_STEPS
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets, all_probs = [], []
    
    for clin_img, derm_img, tabular, targets in tqdm(loader, desc="Validating"):
        clin_img, derm_img, tabular, targets = clin_img.to(device), derm_img.to(device), tabular.to(device), targets.to(device)
        
        with torch.amp.autocast("cuda"):
            logits = model(clin_img, derm_img, tabular, apply_modality_dropout=False)
            hard_targets = (targets > 0.5).float()
            loss = criterion(logits, hard_targets)
            
        total_loss += loss.item()
        all_targets.append(hard_targets.cpu())
        all_probs.append(torch.sigmoid(logits).cpu())
        
    all_targets = torch.cat(all_targets).numpy()
    all_probs = torch.cat(all_probs).numpy()
    
    opt_thresholds = optimize_thresholds(all_targets, all_probs)
    all_preds = (all_probs >= np.array(opt_thresholds)).astype(int)
    
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return total_loss / len(loader), macro_f1, opt_thresholds

def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | F1-Weighted Tuned Ensemble VI (ConvNeXt-S + SwinV2-S)")
    
    train_df = pd.read_csv(PREPROCESSED_DIR / "train_data.csv")
    val_df = pd.read_csv(PREPROCESSED_DIR / "val_data.csv")
    
    class_counts = train_df[CLASSES].sum(axis=0).values
    total_samples = len(train_df)
    
    pos_weights = np.clip((total_samples - class_counts) / (class_counts + 1e-5), 1.0, 15.0)
    pos_weights_tensor = torch.tensor(pos_weights, dtype=torch.float32).to(device)
    
    train_loader = get_balanced_loader(train_df, BATCH_SIZE)
    val_dataset = MILK10kDataset(val_df, is_train=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    tabular_dim = val_dataset[0][2].shape[0]
    model = DualTransformer(num_classes=NUM_CLASSES, tabular_dim=tabular_dim).to(device)
    criterion = F1WeightedLoss(pos_weights=pos_weights_tensor)
    
    optimizer = torch.optim.AdamW([
        {'params': model.clin_backbone.parameters(), 'lr': LEARNING_RATE * 0.1},
        {'params': model.derm_backbone.parameters(), 'lr': LEARNING_RATE * 0.1},
        {'params': model.tabular_mlp.parameters(), 'lr': LEARNING_RATE},
        {'params': model.classifier.parameters(), 'lr': LEARNING_RATE}
    ], weight_decay=WEIGHT_DECAY)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
    scaler = torch.amp.GradScaler("cuda")
    
    best_macro_f1 = 0.0
    epochs_no_improve = 0
    history = []
    
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS} | LR: {optimizer.param_groups[-1]['lr']:.2e}")
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_macro_f1, opt_thresh = evaluate(model, val_loader, criterion, device)
        
        scheduler.step()
        print(f"Train Loss: {train_loss:.4f} | Val Macro F1: {val_macro_f1:.4f}")
        
        history.append({"Epoch": epoch, "Train_Loss": train_loss, "Val_Loss": val_loss, "Val_Macro_F1": val_macro_f1})
        pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
        
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            epochs_no_improve = 0
            torch.save(model.state_dict(), OUTPUT_DIR / "best_model.pth")
            with open(OUTPUT_DIR / "optimal_thresholds.json", "w") as f:
                json.dump({"thresholds": opt_thresh}, f)
            print(f"New Best Model! Thresh: {[round(t, 2) for t in opt_thresh]}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print("Early stopping triggered.")
                break

if __name__ == "__main__":
    main()