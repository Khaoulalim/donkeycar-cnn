"""Fonctions partagées par l'entraînement et la conduite autonome."""
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

CROP_TOP = 40
CROP_BOTTOM = 20
IMG_H, IMG_W = 66, 200


def preprocess(img):
    """Image PIL -> tableau numpy (IMG_H, IMG_W, 3) avec des valeurs dans [-1, 1]."""
    w, h = img.size
    img = img.crop((0, CROP_TOP, w, h - CROP_BOTTOM))
    img = img.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return x


class PilotNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2), nn.BatchNorm2d(24), nn.ELU(),
            nn.Conv2d(24, 36, kernel_size=5, stride=2), nn.BatchNorm2d(36), nn.ELU(),
            nn.Conv2d(36, 48, kernel_size=5, stride=2), nn.BatchNorm2d(48), nn.ELU(),
            nn.Conv2d(48, 64, kernel_size=3), nn.BatchNorm2d(64), nn.ELU(),
            nn.Conv2d(64, 64, kernel_size=3), nn.BatchNorm2d(64), nn.ELU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 1 * 18, 100), nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(100, 50), nn.ELU(),
            nn.Linear(50, 10), nn.ELU(),
            nn.Linear(10, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.head(self.features(x))
