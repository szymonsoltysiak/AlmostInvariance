import torch
import numpy as np

def get_reference_triangle():
    """
    Returns the coordinates of an equilateral triangle centered at (0,0).
    Shape: (1, 6) flattened [x1, y1, x2, y2, x3, y3]
    """
    angles = torch.tensor([0, 2*np.pi/3, 4*np.pi/3])
    
    x = torch.cos(angles)
    y = torch.sin(angles)
    
    vertices = torch.stack([x, y], dim=1).flatten()
    return vertices.unsqueeze(0)

def get_rotation_matrix(theta):
    """
    Returns 2x2 rotation matrix for a batch of angles.
    theta: (B,)
    Returns: (B, 2, 2)
    """
    c = torch.cos(theta)
    s = torch.sin(theta)
    row1 = torch.stack([c, -s], dim=1)
    row2 = torch.stack([s, c], dim=1)
    return torch.stack([row1, row2], dim=1)

def apply_rotation_to_flat(flat_points, theta):
    """
    Rotates flattened points (B_p, 6) by theta (B_t,).
    Handles broadcasting if B_p=1 and B_t=N.
    """
    B_points = flat_points.shape[0]
    B_theta = theta.shape[0]
    if B_points == 1 and B_theta > 1:
        flat_points = flat_points.repeat(B_theta, 1)
        B_points = B_theta
    points = flat_points.view(B_points, 3, 2)
    R = get_rotation_matrix(theta)
    points_rotated = torch.bmm(points, R.transpose(1, 2))
    
    return points_rotated.view(B_points, -1)

class TriangleDataset(torch.utils.data.Dataset):
    def __init__(self, size=10000):
        self.size = size
        self.ref_triangle = get_reference_triangle() 
        
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        theta = torch.rand(1) * 2 * np.pi
        
        x = apply_rotation_to_flat(self.ref_triangle, theta)
        
        return x.squeeze(0), theta