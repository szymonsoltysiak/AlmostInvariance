import torch
import numpy as np
import matplotlib.pyplot as plt
from models import PointNetReg
from pca_method import get_pca_orientation
from utils import compute_rotation_matrix_from_ortho6d, geodesic_distance

def run_stress_test():
    print("--- EXPERIMENT 3 ---")
    
    steps = 100
    widths = np.linspace(0.8, 1.2, steps)
    dataset = []
    
    print(f"Generating {steps} morphing steps...")
    for w in widths:
        pts = np.random.uniform(-0.5, 0.5, (1024, 3))
        scale = np.array([1.0, w, 0.5])
        pts = pts * scale
        dataset.append(pts)
    
    data_tensor = torch.tensor(np.array(dataset), dtype=torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_tensor = data_tensor.to(device)

    model = PointNetReg().to(device)
    try:
        model.load_state_dict(torch.load("pointnet_slice.pth"))
        print("Successfully loaded 'pointnet_slice.pth'")
    except FileNotFoundError:
        print("ERROR: Run 'solve.py' first to generate weights!")
        return
    model.eval()

    pca_jumps = []
    net_jumps = []
    
    prev_pca = None
    prev_net = None
    
    print("Computing frames...")
    for i in range(steps):
        batch = data_tensor[i].unsqueeze(0)
        
        pca_R = get_pca_orientation(batch)
        if prev_pca is not None:
            diff = geodesic_distance(pca_R, prev_pca).item()
            pca_jumps.append(diff)
        prev_pca = pca_R
        
        with torch.no_grad():
            pred_6d = model(batch)
            net_R = compute_rotation_matrix_from_ortho6d(pred_6d)
            
        if prev_net is not None:
            diff = geodesic_distance(net_R, prev_net).item()
            net_jumps.append(diff)
        prev_net = net_R

    plt.figure(figsize=(10, 6))
    
    plt.plot(pca_jumps, label='PCA (Analytic Slice)', color='red', alpha=0.8, linewidth=2)
    
    plt.plot(net_jumps, label='PointNet (Learned Slice)', color='blue', alpha=0.8, linewidth=2)
    
    plt.axvline(x=50, color='black', linestyle='--', label='Symmetry Point (L=W)')
    
    plt.title("Theorem 4 Validation: Frame Instability at Symmetry")
    plt.xlabel(f"Morph Step (Width: {widths[0]:.1f} -> {widths[-1]:.1f})")
    plt.ylabel("Frame Jump (Degrees vs Previous Step)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_file = "theorem4_result.png"
    plt.savefig(output_file)
    print(f"\nResult saved to {output_file}")
    plt.show()

if __name__ == "__main__":
    run_stress_test()