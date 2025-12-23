import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from geometry import TriangleDataset, get_reference_triangle, apply_rotation_to_flat
from models import Canonicalizer
import numpy as np
import os

def symmetric_loss(input_points, pred_correction_vec):
    """
    Calculates the loss against the 3 symmetric ground truths.
    """
    B = input_points.shape[0]
    ref = get_reference_triangle().to(input_points.device)
    
    phi_pred = torch.atan2(pred_correction_vec[:, 1], pred_correction_vec[:, 0])
    canon_pred = apply_rotation_to_flat(input_points, phi_pred)
    
    target_0   = ref.repeat(B, 1)
    target_120 = apply_rotation_to_flat(ref, torch.full((B,), 2*np.pi/3).to(ref.device))
    target_240 = apply_rotation_to_flat(ref, torch.full((B,), 4*np.pi/3).to(ref.device))
    
    loss_0   = torch.mean((canon_pred - target_0)**2, dim=1)
    loss_120 = torch.mean((canon_pred - target_120)**2, dim=1)
    loss_240 = torch.mean((canon_pred - target_240)**2, dim=1)
    
    loss_min, _ = torch.min(torch.stack([loss_0, loss_120, loss_240], dim=1), dim=1)
    
    return loss_min.mean()

def gradient_penalty(model, x):
    """Calculates ||grad_output_wrt_input||^2 to enforce smoothness."""
    x.requires_grad_(True)
    out = model(x)
    grad_outputs = torch.ones_like(out)
    grads = torch.autograd.grad(
        outputs=out, 
        inputs=x, 
        grad_outputs=grad_outputs,
        create_graph=True
    )[0]
    return torch.mean(grads**2)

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
            loss = symmetric_loss(x, pred_vec)
            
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
    train_and_save(mode='discontinuous', use_penalty=False, filename='models/model_a.pth')
    train_and_save(mode='continuous', use_penalty=True, filename='models/model_b.pth')