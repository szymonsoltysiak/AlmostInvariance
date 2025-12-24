import torch

def get_pca_orientation(pcd):
    """
    Computes PCA frames.
    Resolves ambiguity by forcing positive octant for max component.
    """
    B, N, D = pcd.shape
    centroid = torch.mean(pcd, dim=1, keepdim=True)
    pcd_centered = pcd - centroid
    
    cov = torch.bmm(pcd_centered.transpose(1, 2), pcd_centered) / N
    e, v = torch.linalg.eigh(cov) 
    
    idx = torch.argsort(e, dim=1, descending=True)
    v = torch.gather(v, 2, idx.unsqueeze(1).expand(-1, 3, -1))
    
    for b in range(B):
        for i in range(3):
            if v[b, torch.argmax(torch.abs(v[b, :, i])), i] < 0:
                v[b, :, i] *= -1
        
        if torch.det(v[b]) < 0:
            v[b, :, 2] *= -1
            
    return v