

# model_stage1.py

import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights


def build_stage1_model():
    """
    Stage 1 model:
    0 = No Card
    1 = Card
    """
    model = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(512, 1)
    )
    return model


def load_stage1_model(weights_path: str, device: torch.device):
    """
    Build the stage 1 model and load trained weights.
    """
    model = build_stage1_model()

    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model