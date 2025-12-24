import torch
import torch.nn as nn
import torch.nn.functional as F

# --- EXP1: SimpleClassifier ---
class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.MaxPool2d(2), 
            nn.Dropout(0.25),
            nn.Flatten(),
            nn.Linear(9216, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.net(x)

# --- EXP1: ScaledSpecNormConv2d ---
class ScaledSpecNormConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, alpha=1.0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.alpha = alpha
        if self.alpha is not None:
            self.conv = nn.utils.spectral_norm(self.conv)
    def forward(self, x):
        out = self.conv(x)
        if self.alpha is not None: out = out * self.alpha 
        return out

# --- EXP1: Canonicalizer (image) ---
class CanonicalizerImage(nn.Module):
    def __init__(self, alpha=None):
        super().__init__()
        self.alpha = alpha
        self.enc1 = ScaledSpecNormConv2d(1, 32, 3, 2, 1, alpha=alpha) 
        self.enc2 = ScaledSpecNormConv2d(32, 64, 3, 2, 1, alpha=alpha)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64*7*7, 64*7*7) 
        if alpha is not None: self.fc = nn.utils.spectral_norm(self.fc)
        self.dec1 = nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=1)
        self.dec2 = nn.ConvTranspose2d(32, 1, 3, 2, 1, output_padding=1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = torch.relu(self.enc1(x))
        x = torch.relu(self.enc2(x))
        x_flat = self.flatten(x)
        x_neck = torch.relu(self.fc(x_flat))
        if self.alpha is not None: x_neck = x_neck * self.alpha
        x_neck = x_neck.view(-1, 64, 7, 7)
        x = torch.relu(self.dec1(x_neck))
        return self.sigmoid(self.dec2(x))

# --- EXP2: Canonicalizer (triangle) ---
class CanonicalizerTriangle(nn.Module):
    def __init__(self, mode='discontinuous'):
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
        feats = self.net(x)
        raw_vec = self.head(feats)
        norm = torch.norm(raw_vec, dim=1, keepdim=True) + 1e-8
        return raw_vec / norm
    def get_angle(self, x):
        vec = self.forward(x)
        return torch.atan2(vec[:, 1], vec[:, 0])

# --- EXP3: PointNetReg ---
class PointNetReg(nn.Module):
    def __init__(self):
        super(PointNetReg, self).__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 6) 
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

# --- EXP3_2: PointNetRelaxed ---
class PointNetRelaxed(nn.Module):
    def __init__(self):
        super(PointNetRelaxed, self).__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 9)

    def forward(self, x):
        x = x.transpose(1, 2) # (B, 3, N)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        out_matrix = self.fc3(x).view(-1, 3, 3)
        return out_matrix