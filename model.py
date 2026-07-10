import torch
import torch.nn as nn
import timm
from config import *

class DualTransformer(nn.Module):
    def __init__(self, num_classes=11, tabular_dim=16):
        super().__init__()
        
        #
        self.clin_backbone = timm.create_model("convnext_small", pretrained=True, num_classes=0, drop_path_rate=0.3)
        self.derm_backbone = timm.create_model("swinv2_small_window16_256", pretrained=True, num_classes=0, drop_path_rate=0.3)
        
        #
        self.clin_backbone.set_grad_checkpointing(enable=True)
        self.derm_backbone.set_grad_checkpointing(enable=True)
        
        clin_dim = self.clin_backbone.num_features
        derm_dim = self.derm_backbone.num_features
        
        self.tabular_mlp = nn.Sequential(
            nn.Linear(tabular_dim, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.3)
        )
        
        combined_dim = clin_dim + derm_dim + 128
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, clin_img, derm_img, tabular_data, apply_modality_dropout=False):
        if apply_modality_dropout and self.training:
            if torch.rand(1).item() < MODALITY_DROPOUT_PROB:
                if torch.rand(1).item() < 0.5:
                    clin_img = torch.zeros_like(clin_img)
                else:
                    derm_img = torch.zeros_like(derm_img)

        f_clin = self.clin_backbone(clin_img)
        f_derm = self.derm_backbone(derm_img)
        f_tab = self.tabular_mlp(tabular_data)
        
        features = torch.cat([f_clin, f_derm, f_tab], dim=1)
        logits = self.classifier(features)
        
        return logits