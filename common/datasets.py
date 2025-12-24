import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF

# --- EXP1: RotatedMNIST ---
class RotatedMNIST(Dataset):
    def __init__(self, root='./data', train=False):
        self.mnist = datasets.MNIST(root, train=train, download=True, transform=transforms.ToTensor())
    def __len__(self): return len(self.mnist)
    def __getitem__(self, idx):
        img, label = self.mnist[idx]
        angle = np.random.uniform(0, 360)
        img_rotated = TF.rotate(img, angle)
        return img_rotated, img, label

# --- EXP2: TriangleDataset ---
def get_reference_triangle():
    angles = torch.tensor([0, 2*np.pi/3, 4*np.pi/3])
    x = torch.cos(angles)
    y = torch.sin(angles)
    vertices = torch.stack([x, y], dim=1).flatten()
    return vertices.unsqueeze(0)

def get_rotation_matrix(theta):
    c = torch.cos(theta)
    s = torch.sin(theta)
    row1 = torch.stack([c, -s], dim=1)
    row2 = torch.stack([s, c], dim=1)
    return torch.stack([row1, row2], dim=1)

def apply_rotation_to_flat(flat_points, theta):
    B_points = flat_points.shape[0]
    B_theta = theta.shape[0]
    if B_points == 1 and B_theta > 1:
        flat_points = flat_points.repeat(B_theta, 1)
        B_points = B_theta
    points = flat_points.view(B_points, 3, 2)
    R = get_rotation_matrix(theta)
    points_rotated = torch.bmm(points, R.transpose(1, 2))
    return points_rotated.view(B_points, -1)

class TriangleDataset(Dataset):
    def __init__(self, size=10000):
        self.size = size
        self.ref_triangle = get_reference_triangle() 
    def __len__(self):
        return self.size
    def __getitem__(self, idx):
        theta = torch.rand(1) * 2 * np.pi
        x = apply_rotation_to_flat(self.ref_triangle, theta)
        return x.squeeze(0), theta

# --- EXP3: TripodDataset ---
class TripodDataset(Dataset):
    def __init__(self, length=2000, num_points=1024):
        self.length = length
        self.num_points = num_points
    def __len__(self):
        return self.length
    def __getitem__(self, idx):
        n_x = int(self.num_points * 0.5)
        n_y = int(self.num_points * 0.3)
        n_z = self.num_points - n_x - n_y
        arm_x = np.zeros((n_x, 3))
        arm_x[:, 0] = np.random.uniform(0, 1.0, n_x)
        arm_x[:, 1:] = np.random.normal(0, 0.01, (n_x, 2))
        arm_y = np.zeros((n_y, 3))
        arm_y[:, 1] = np.random.uniform(0, 0.5, n_y)
        arm_y[:, [0,2]] = np.random.normal(0, 0.01, (n_y, 2))
        arm_z = np.zeros((n_z, 3))
        arm_z[:, 2] = np.random.uniform(0, 0.25, n_z)
        arm_z[:, [0,1]] = np.random.normal(0, 0.01, (n_z, 2))
        points = np.concatenate([arm_x, arm_y, arm_z], axis=0)
        points -= np.mean(points, axis=0)
        q, r = np.linalg.qr(np.random.randn(3, 3))
        d = np.diagonal(r)
        q = q * (d / np.abs(d))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1 
        points = points @ q
        return torch.tensor(points, dtype=torch.float32), torch.tensor(q, dtype=torch.float32)
