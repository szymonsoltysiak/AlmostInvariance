import torch
import torch.nn as nn

class Canonicalizer(nn.Module):
    def __init__(self, mode='discontinuous'):
        """
        mode: 'discontinuous' (ReLU, Model A) or 'continuous' (Tanh, Model B)
        """
        super().__init__()
        
        if mode == 'discontinuous':
            self.act = nn.ReLU()
        else:
            self.act = nn.Tanh()
            
        self.net = nn.Sequential(
            nn.Linear(6, 64),
            self.act,
            nn.Linear(64, 64),
            self.act,
            nn.Linear(64, 64),
            self.act
        )
        
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        """
        Input: (B, 6)
        Output: (B, 2) representing [cos_phi, sin_phi]
        """
        feats = self.net(x)
        raw_vec = self.head(feats)
        
        norm = torch.norm(raw_vec, dim=1, keepdim=True) + 1e-8
        return raw_vec / norm
        
    def get_angle(self, x):
        """Helper to get the actual angle in radians"""
        vec = self.forward(x)
        return torch.atan2(vec[:, 1], vec[:, 0])