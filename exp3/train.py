import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader

def compute_rotation_matrix_from_ortho6d(ortho6d):
    x_raw = ortho6d[:, 0:3]
    y_raw = ortho6d[:, 3:6]
    x = F.normalize(x_raw, dim=-1)
    dot = torch.sum(x * y_raw, dim=-1, keepdim=True)
    y = y_raw - dot * x
    y = F.normalize(y, dim=-1)
    z = torch.cross(x, y, dim=-1)
    matrix = torch.stack((x, y, z), dim=-1)
    return matrix

def cosine_distance_loss(pred_R, gt_R):
    R_diff = torch.bmm(pred_R, gt_R.transpose(1, 2))
    tr = R_diff.diagonal(dim1=-2, dim2=-1).sum(-1)
    loss = 1.0 - (tr / 3.0)
    return loss.mean()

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
            
        rot_matrix = torch.tensor(q, dtype=torch.float32)
        
        points_tensor = torch.tensor(points, dtype=torch.float32)
        points_rotated = points_tensor @ rot_matrix.T
        target_rotation = rot_matrix.T
        
        return points_rotated, target_rotation

class PointNetReg(nn.Module):
    def __init__(self):
        super(PointNetReg, self).__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 6) 
        
        nn.init.normal_(self.fc3.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.fc3.bias)
        with torch.no_grad():
            self.fc3.bias[0] = 1.0 
            self.fc3.bias[4] = 1.0

    def forward(self, x):
        x = x.transpose(2, 1)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x) 
        return x

def train():
    print("--- TRAINING POINTNET REGRESSOR ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = PointNetReg().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    dataset = TripodDataset(length=10000)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    model.train()
    
    for epoch in range(100):
        total_loss = 0
        for points, targets in loader:
            points, targets = points.to(device), targets.to(device)
            optimizer.zero_grad()
            
            pred_6d = model(points)
            pred_R = compute_rotation_matrix_from_ortho6d(pred_6d)
            loss = cosine_distance_loss(pred_R, targets)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")
        
        if avg_loss < 0.05:
            print("Final loss threshold reached, stopping training.")
            torch.save(model.state_dict(), "pointnet_slice.pth")
            break

if __name__ == "__main__":
    train()