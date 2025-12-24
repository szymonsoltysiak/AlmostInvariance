import torch

def soft_frame_so3(points, epsilon=0.1):
    """
    Implementation of Construction 6.2: Soft-Oriented Frame
    points: (B, N, 3)
    Returns: (B, 3, 3) matrix (NOT strictly orthogonal)
    """
    centroid = points.mean(dim=1, keepdim=True)
    centered = points - centroid
    
    U, S, _ = torch.linalg.svd(centered.transpose(1, 2))
    
    projected = torch.bmm(centered, U)
    skew = (projected ** 3).mean(dim=1)
    
    weights = torch.tanh(skew / epsilon)
    
    soft_U = U * weights.unsqueeze(1)
    
    return soft_U.transpose(1, 2)

def soft_align_so2(points, epsilon=0.1):
    """
    Implementation of Construction 6.1: Soft SO(2) Alignment
    """
    direction = points.sum(dim=1)
    norm = torch.norm(direction, dim=1, keepdim=True)
    
    scale = torch.sigmoid((norm - epsilon) * 10) 
    
    angle = torch.atan2(direction[:,1], direction[:,0])
    c, s = torch.cos(angle), torch.sin(angle)
    R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).permute(2, 0, 1)
    
    return scale.unsqueeze(1) * R
