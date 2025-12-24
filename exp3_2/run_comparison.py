import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Required for 3D projection
from common.models import PointNetReg, PointNetRelaxed
from common.soft_baselines import soft_frame_so3
from common.utils import compute_frame_norm, geodesic_distance, compute_rotation_matrix_from_ortho6d
from common.pca_method import get_pca_orientation

def run_comparison():
    print("--- FINAL COMPARISON: HARD vs SOFT vs RELAXED ---")
    steps = 100
    widths = np.linspace(0.8, 1.2, steps)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Models
    model_hard = PointNetReg().to(device)
    try:
        model_hard.load_state_dict(torch.load("exp3/pointnet_slice.pth"))
        print("Loaded Hard Model")
    except FileNotFoundError:
        print("Error: exp3/pointnet_slice.pth not found. Generating dummy weights for testing.")
    model_hard.eval()

    model_relaxed = PointNetRelaxed().to(device)
    try:
        model_relaxed.load_state_dict(torch.load("exp3_2/pointnet_relaxed.pth"))
        print("Loaded Relaxed Model")
        model_relaxed.eval()
    except:
        print("Warning: pointnet_relaxed.pth not found. Skipping learned-soft.")
        model_relaxed = None

    # Added "dets" to results storage
    results = {
        "PCA (Hard)": {"jumps": [], "norms": [], "dets": []},
        "PointNet (Hard)": {"jumps": [], "norms": [], "dets": []},
        "Analytic Soft": {"jumps": [], "norms": [], "dets": []},
        "PointNet (Relaxed)": {"jumps": [], "norms": [], "dets": []}
    }
    prev_frames = {k: None for k in results.keys()}

    print("Running Morph Stress Test...")
    # Use enumerate to get the index 'i' for snapshots
    for i, w in enumerate(widths):
        pts = np.random.uniform(-0.5, 0.5, (1024, 3))
        # Scale: x=1.0, y=w (morphing), z=0.5
        pts = pts * np.array([1.0, w, 0.5])
        batch = torch.tensor(pts, dtype=torch.float32).unsqueeze(0).to(device)  # (1, N, 3)

        frames = {}
        # 1. PCA (Hard)
        frames["PCA (Hard)"] = get_pca_orientation(batch)

        # 2. PointNet (Hard)
        with torch.no_grad():
            frames["PointNet (Hard)"] = compute_rotation_matrix_from_ortho6d(model_hard(batch))

        # 3. Analytic Soft
        frames["Analytic Soft"] = soft_frame_so3(batch, epsilon=0.05)

        # 4. PointNet (Relaxed)
        if model_relaxed:
            with torch.no_grad():
                frames["PointNet (Relaxed)"] = model_relaxed(batch)
        else:
             frames["PointNet (Relaxed)"] = None

        # --- METRICS ---
        for name, current_F in frames.items():
            if current_F is None:
                results[name]["jumps"].append(0)
                results[name]["norms"].append(0)
                results[name]["dets"].append(0)
                continue
            
            # Metric 1: Norm (Mean length of basis vectors)
            norm_val = compute_frame_norm(current_F).item()
            results[name]["norms"].append(norm_val)

            # Metric 2: Determinant (Volume/Reflection check)
            det_val = torch.det(current_F).item()
            results[name]["dets"].append(det_val)

            # Metric 3: Jump (Stability)
            if prev_frames[name] is not None:
                diff = torch.norm(current_F - prev_frames[name]).item()
                results[name]["jumps"].append(diff)
            else:
                results[name]["jumps"].append(0)
            
            prev_frames[name] = current_F

    # --- PLOTTING ---
    # Now using 3 subplots: Jump, Norm, Determinant
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15), sharex=True)
    
    colors = {"PCA (Hard)": "gray", "PointNet (Hard)": "blue", 
              "Analytic Soft": "green", "PointNet (Relaxed)": "orange"}
    
    for name, data in results.items():
        if not data["norms"]:
            continue
        
        # Plot Instability
        ax1.plot(widths, data["jumps"], label=name, color=colors.get(name, "black"))
        
        # Plot Collapse (Norm)
        ax2.plot(widths, data["norms"], label=name, color=colors.get(name, "black"))
        
        # Plot Degeneracy (Determinant)
        ax3.plot(widths, data["dets"], label=name, color=colors.get(name, "black"))

    # Formatting
    ax1.set_title("Instability: Frame Difference vs Previous Step")
    ax1.set_ylabel("Frobenius Jump")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Collapse: Frame Norm")
    ax2.set_ylabel("Mean Vector Norm (1.0 = Rigid)")
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=1.0, color='red', linestyle='--', alpha=0.5)

    ax3.set_title("Volume: Determinant")
    ax3.set_ylabel("Det (1=Rigid, 0=Flat)")
    ax3.set_xlabel("Prism Width (Symmetry at 1.0)")
    ax3.grid(True, alpha=0.3)
    ax3.axvline(x=1.0, color='red', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig("final_comparison.png")
    print("\nComparison saved to final_comparison.png")
    plt.show() # Uncomment if running locally with display

if __name__ == "__main__":
    run_comparison()