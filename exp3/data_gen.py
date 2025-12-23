import torch
import numpy as np

def generate_morphing_prism_sequence(steps=100, num_points=1024):
    """
    Generates a sequence of point clouds.
    Shape starts as [1, 0.5, 0.5] and morphs to [1, 1.5, 0.5].
    Symmetry crossing happens at step where width == 1.0 (approx step 50).
    """
    width_range = np.linspace(0.8, 1.2, steps)
    dataset = []
    
    for w in width_range:
        l, h = 1.0, 0.5
        
        points = []
        pts = np.random.uniform(-1, 1, (num_points, 3))
        
        scales = np.array([l, w, h])
        pts = pts * scales
        
        dataset.append(pts)
        
    return torch.tensor(np.array(dataset), dtype=torch.float32)