import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from common.models import PointNetRelaxed
from common.datasets import TripodDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
dataset = TripodDataset(length=2000, num_points=1024)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = PointNetRelaxed().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

EPOCHS = 30
for epoch in range(EPOCHS):
    total_loss = 0
    for pts, target_rot in loader:
        pts = pts.to(DEVICE)  # (B, N, 3)
        target_rot = target_rot.to(DEVICE)  # (B, 3, 3)
        optimizer.zero_grad()
        pred_matrix = model(pts)  # (B, 3, 3)
        canonical_pts = torch.bmm(pts, pred_matrix.transpose(1, 2))
        target_pts = torch.bmm(pts, target_rot.transpose(1, 2))
        loss = criterion(canonical_pts, target_pts)
        # Optional: Encourage non-zero frames
        # loss += 0.01 * (torch.norm(pred_matrix) - np.sqrt(3))**2
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(loader):.4f}")

# Save model
torch.save(model.state_dict(), "pointnet_relaxed.pth")
print("Saved model to pointnet_relaxed.pth")
