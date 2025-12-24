import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
import numpy as np
import os
import argparse
from common.models import ScaledSpecNormConv2d, CanonicalizerImage as Canonicalizer
from common.utils import EarlyStopping
from common.datasets import RotatedMNIST

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE=='cuda':
    print(f"Using GPU for training: {torch.cuda.get_device_name(torch.cuda.current_device())}")
else:
    print("Using CPU for training. This may be slow.")
os.makedirs('models', exist_ok=True)

def train_single_model(alpha, epochs=50, patience=5):
    if alpha is None:
        model_name = "alpha_unbounded"
        print(f"\n=== Training Model: Unbounded (No Spec Norm) ===")
    else:
        model_name = f"alpha_{alpha}"
        print(f"\n=== Training Model: Alpha = {alpha} ===")

    train_loader = DataLoader(RotatedMNIST(train=True), batch_size=64, shuffle=True)
    val_loader   = DataLoader(RotatedMNIST(train=False), batch_size=64, shuffle=False)
    
    model = Canonicalizer(alpha=alpha).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    early_stopper = EarlyStopping(patience=patience, min_delta=0.0001)
    save_path = f"models/{model_name}.pth"
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for rot_img, target_img, _ in train_loader:
            rot_img, target_img = rot_img.to(DEVICE), target_img.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(rot_img)
            loss = criterion(output, target_img)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for rot_img, target_img, _ in val_loader:
                rot_img, target_img = rot_img.to(DEVICE), target_img.to(DEVICE)
                output = model(rot_img)
                loss = criterion(output, target_img)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f}")

        is_best = early_stopper(avg_val_loss)
        
        if is_best:
            torch.save(model.state_dict(), save_path)
            
        if early_stopper.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}!")
            break

    print(f"Training Complete. Best model saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Canonicalizer with Early Stopping.')
    parser.add_argument('--alpha', type=float, default=None, 
                        help='Scalar multiplier for Spectral Norm. If not set, trains unbounded.')
    parser.add_argument('--epochs', type=int, default=50, help='Max training epochs.')
    parser.add_argument('--patience', type=int, default=5, help='Epochs to wait for improvement.')

    args = parser.parse_args()
    
    train_single_model(args.alpha, args.epochs, args.patience)