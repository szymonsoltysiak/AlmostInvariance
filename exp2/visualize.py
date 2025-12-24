import torch
import numpy as np
import matplotlib.pyplot as plt
from common.datasets import get_reference_triangle, apply_rotation_to_flat
from common.models import CanonicalizerTriangle as Canonicalizer
import os

def load_model(mode, filename):
    model = Canonicalizer(mode)
    if os.path.exists(filename):
        model.load_state_dict(torch.load(filename))
        model.eval()
        print(f"Loaded {filename}")
    else:
        print(f"Error: {filename} not found. Run train.py first.")
    return model

def run_visualization():
    model_a = load_model('discontinuous', 'exp2/models/model_a.pth')
    model_b = load_model('continuous', 'exp2/models/model_b.pth')
    
    ref = get_reference_triangle()
    angles_deg = np.linspace(0, 360, 360)
    angles_rad = torch.tensor(np.deg2rad(angles_deg), dtype=torch.float32)
    
    inputs = apply_rotation_to_flat(ref.repeat(360, 1), angles_rad)
    
    with torch.no_grad():
        correction_a = model_a.get_angle(inputs).numpy()
        correction_b = model_b.get_angle(inputs).numpy()
        
    def to_canonical_frame(input_rad, correction_rad):
        final_rad = input_rad.numpy() + correction_rad
        final_deg = np.rad2deg(final_rad)
        return final_deg % 120 

    y_a = to_canonical_frame(angles_rad, correction_a)
    y_b = to_canonical_frame(angles_rad, correction_b)

    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(angles_deg, y_a, s=2, label='Model A (ReLU)', color='blue')
    plt.title("Model A: Discontinuous (Sawtooth)")
    plt.xlabel("Input Rotation (Deg)")
    plt.ylabel("Canonical Orientation (Mod 120)")
    plt.grid(True, alpha=0.3)
    plt.ylim(-10, 130)
    
    plt.subplot(1, 2, 2)
    plt.scatter(angles_deg, y_b, s=2, label='Model B (Smooth+Reg)', color='red')
    plt.title("Model B: Forced Continuous (Failure)")
    plt.xlabel("Input Rotation (Deg)")
    plt.ylabel("Canonical Orientation (Mod 120)")
    plt.grid(True, alpha=0.3)
    plt.ylim(-10, 130)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_visualization()