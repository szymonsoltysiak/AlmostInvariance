import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from common.datasets import TriangleDataset, get_reference_triangle, apply_rotation_to_flat
from common.models import CanonicalizerTriangle as Canonicalizer
from common.utils import symmetric_loss, gradient_penalty
import numpy as np
import os

def train_and_save(mode, use_penalty, filename, epochs=50):
    print(f"--- Training {filename} [Mode: {mode}, Penalty: {use_penalty}] ---")
    
    dataset = TriangleDataset(size=5000)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    model = Canonicalizer(mode)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (x, _) in enumerate(loader):
            optimizer.zero_grad()
            pred_vec = model(x)
            loss = symmetric_loss(x, pred_vec, get_reference_triangle, apply_rotation_to_flat)
            
            if use_penalty:
                gp = gradient_penalty(model, x)
                loss += 1.0 * gp 
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss {total_loss/len(loader):.4f}")
    
    torch.save(model.state_dict(), filename)
    print(f"Saved model to {filename}")

if __name__ == "__main__":
    train_and_save(mode='discontinuous', use_penalty=False, filename='exp2/models/model_a.pth')
    train_and_save(mode='continuous', use_penalty=True, filename='exp2/models/model_b.pth')