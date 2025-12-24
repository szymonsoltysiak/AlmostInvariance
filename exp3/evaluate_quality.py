import torch
import numpy as np
import matplotlib.pyplot as plt
from common.models import PointNetReg
from pca_method import get_pca_orientation
from common.utils import compute_rotation_matrix_from_ortho6d, geodesic_distance

def run_inference_batched(model, data, batch_size=32):
    """
    Runs model inference in smaller chunks to avoid CUDA OOM.
    """
    model.eval()
    outputs = []
    total = len(data)
    
    with torch.no_grad():
        for i in range(0, total, batch_size):
            batch = data[i : i + batch_size]
            pred_6d = model(batch)
            net_R = compute_rotation_matrix_from_ortho6d(pred_6d)
            outputs.append(net_R)
            
    return torch.cat(outputs, dim=0)

def generate_tripod_batch(batch_size=1000):
    dataset = []
    targets = []
    
    for _ in range(batch_size):
        n_x, n_y, n_z = 512, 300, 212
        pts = []
        x = np.zeros((n_x, 3)); x[:, 0] = np.random.uniform(0, 1.0, n_x)
        y = np.zeros((n_y, 3)); y[:, 1] = np.random.uniform(0, 0.5, n_y)
        z = np.zeros((n_z, 3)); z[:, 2] = np.random.uniform(0, 0.25, n_z)
        
        points = np.concatenate([x, y, z], axis=0)
        points -= np.mean(points, axis=0)
        
        q, r = np.linalg.qr(np.random.randn(3, 3))
        d = np.diagonal(r); q = q * (d / np.abs(d))
        if np.linalg.det(q) < 0: q[:, 0] *= -1
        
        R = torch.tensor(q, dtype=torch.float32)
        P = torch.tensor(points, dtype=torch.float32) @ R.T
        
        dataset.append(P)
        targets.append(R.T)
        
    return torch.stack(dataset), torch.stack(targets)

def compute_box_alignment_error(pred_R, input_R_gt):
    # Canonical = Input @ Pred
    # Total = Input_GT @ Pred^T (Should be Identity-ish)
    total_R = torch.bmm(input_R_gt, pred_R.transpose(1, 2))
    
    max_vals, _ = torch.max(torch.abs(total_R), dim=1)
    max_vals = torch.clamp(max_vals, 0.0, 1.0)
    angles = torch.rad2deg(torch.acos(max_vals))
    return torch.mean(angles, dim=1)

def evaluate_quality():
    print("--- EVALUATING CANONICALIZATION QUALITY ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = PointNetReg().to(device)
    try:
        model.load_state_dict(torch.load("pointnet_slice.pth"))
        print("Model loaded.")
    except:
        print("Error: Train model first.")
        return
    model.eval()

    print("\nTest 1: Asymmetric Tripod (N=1000)")
    inputs, targets = generate_tripod_batch(1000)
    inputs, targets = inputs.to(device), targets.to(device)
    
    pca_R = get_pca_orientation(inputs)
    pca_errs = []
    for i in range(len(pca_R)):
        err = geodesic_distance(pca_R[i].unsqueeze(0), targets[i].unsqueeze(0)).item()
        pca_errs.append(err)

    net_R = run_inference_batched(model, inputs, batch_size=32)
    
    net_errs = geodesic_distance(net_R, targets).cpu().numpy()
    pca_errs = np.array(pca_errs)
    
    print(f"  PCA Mean Error:      {np.mean(pca_errs):.2f}°")
    print(f"  PointNet Mean Error: {np.mean(net_errs):.2f}°")
    
    del inputs, targets, net_R, pca_R
    torch.cuda.empty_cache()
    
    print("\nTest 2: Morphing Prism (Checking Box Alignment)")
    prisms = []
    prism_rots = []
    for _ in range(1000):
        pts = np.random.uniform(-0.5, 0.5, (1024, 3)) * np.array([1.0, 1.0, 0.5])
        
        q, r = np.linalg.qr(np.random.randn(3, 3)); d = np.diagonal(r); q = q * (d/np.abs(d))
        if np.linalg.det(q) < 0: q[:,0]*=-1
        rot = torch.tensor(q, dtype=torch.float32)
        
        prisms.append(torch.tensor(pts, dtype=torch.float32) @ rot.T)
        prism_rots.append(rot)
        
    prisms = torch.stack(prisms).to(device)
    prism_rots = torch.stack(prism_rots).to(device)
    
    pca_R_prism = get_pca_orientation(prisms)
    
    net_R_prism = run_inference_batched(model, prisms, batch_size=32)
        
    pca_box_err = compute_box_alignment_error(pca_R_prism, prism_rots).cpu().numpy()
    net_box_err = compute_box_alignment_error(net_R_prism, prism_rots).cpu().numpy()
    
    print(f"  PCA Alignment Error:      {np.mean(pca_box_err):.2f}°")
    print(f"  PointNet Alignment Error: {np.mean(net_box_err):.2f}°")
    
    # Plot
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(pca_errs, bins=50, alpha=0.5, color='red', label='PCA')
    plt.hist(net_errs, bins=50, alpha=0.5, color='blue', label='PointNet')
    plt.title("Test 1: Tripod Accuracy\n(PCA fails direction, PointNet learns it)")
    plt.xlabel("Error (Degrees)")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.hist(pca_box_err, bins=50, alpha=0.5, color='red', label='PCA')
    plt.hist(net_box_err, bins=50, alpha=0.5, color='blue', label='PointNet')
    plt.title("Test 2: Prism Alignment\n(Both should be good)")
    plt.xlabel("Off-Axis Error (Degrees)")
    plt.legend()
    
    plt.savefig("quality_check.png")
    print("\nSaved histogram to quality_check.png")
    plt.show()

if __name__ == "__main__":
    evaluate_quality()