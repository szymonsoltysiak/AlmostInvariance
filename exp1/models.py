import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.MaxPool2d(2), 
            nn.Dropout(0.25),
            nn.Flatten(),
            nn.Linear(9216, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

class ScaledSpecNormConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, alpha=1.0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.alpha = alpha
        if self.alpha is not None:
            self.conv = nn.utils.spectral_norm(self.conv)
    def forward(self, x):
        out = self.conv(x)
        if self.alpha is not None: out = out * self.alpha 
        return out

class Canonicalizer(nn.Module):
    def __init__(self, alpha=None):
        super().__init__()
        self.alpha = alpha
        self.enc1 = ScaledSpecNormConv2d(1, 32, 3, 2, 1, alpha=alpha) 
        self.enc2 = ScaledSpecNormConv2d(32, 64, 3, 2, 1, alpha=alpha)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64*7*7, 64*7*7) 
        if alpha is not None: self.fc = nn.utils.spectral_norm(self.fc)
        self.dec1 = nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=1)
        self.dec2 = nn.ConvTranspose2d(32, 1, 3, 2, 1, output_padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.relu(self.enc1(x))
        x = torch.relu(self.enc2(x))
        x_flat = self.flatten(x)
        x_neck = torch.relu(self.fc(x_flat))
        if self.alpha is not None: x_neck = x_neck * self.alpha
        x_neck = x_neck.view(-1, 64, 7, 7)
        x = torch.relu(self.dec1(x_neck))
        return self.sigmoid(self.dec2(x))

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
            return True 
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False 
        else:
            self.best_loss = val_loss
            self.counter = 0
            return True 
