import torch
import torch.nn.functional as F

def compute_rotation_matrix_from_ortho6d(ortho6d):
    """
    Converts 6D raw output to 3x3 rotation matrix using Gram-Schmidt.
    """
    x_raw = ortho6d[:, 0:3]
    y_raw = ortho6d[:, 3:6]

    x = F.normalize(x_raw, dim=-1)
    dot = torch.sum(x * y_raw, dim=-1, keepdim=True)
    y = y_raw - dot * x
    y = F.normalize(y, dim=-1)
    z = torch.cross(x, y, dim=-1)

    matrix = torch.stack((x, y, z), dim=-1)
    return matrix

def geodesic_distance(R1, R2):
    """
    Computes angle in degrees between two rotation matrices.
    """
    R_diff = torch.bmm(R1, R2.transpose(1, 2))
    tr = R_diff.diagonal(dim1=-2, dim2=-1).sum(-1)
    
    cos_theta = (tr - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
    
    return torch.rad2deg(torch.acos(cos_theta))