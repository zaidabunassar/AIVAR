
# model_stage2.py

import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights


def build_stage2_model():
    """
    Stage 2 model:
    0 = Yellow
    1 = Red
    """
    model = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(512, 1)
    )
    return model


def load_stage2_model(weights_path: str, device: torch.device):
    """
    Build the stage 2 model and load trained weights.
    """
    model = build_stage2_model()

    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model