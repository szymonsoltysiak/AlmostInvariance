import torch
import torch.nn.functional as F
import numpy as np

# --- EXP1: EarlyStopping ---
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    def __call__(self, val_loss):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

# --- EXP2: Losses and Penalties ---
def symmetric_loss(input_points, pred_correction_vec, get_reference_triangle, apply_rotation_to_flat):
    B = input_points.shape[0]
    ref = get_reference_triangle().to(input_points.device)
    phi_pred = torch.atan2(pred_correction_vec[:, 1], pred_correction_vec[:, 0])
    canon_pred = apply_rotation_to_flat(input_points, phi_pred)
    target_0   = ref.repeat(B, 1)
    target_120 = apply_rotation_to_flat(ref, torch.full((B,), 2*np.pi/3).to(ref.device))
    target_240 = apply_rotation_to_flat(ref, torch.full((B,), 4*np.pi/3).to(ref.device))
    loss_0   = torch.mean((canon_pred - target_0)**2, dim=1)
    loss_120 = torch.mean((canon_pred - target_120)**2, dim=1)
    loss_240 = torch.mean((canon_pred - target_240)**2, dim=1)
    loss_min, _ = torch.min(torch.stack([loss_0, loss_120, loss_240], dim=1), dim=1)
    return loss_min.mean()

def gradient_penalty(model, x):
    x.requires_grad_(True)
    out = model(x)
    grad_outputs = torch.ones_like(out)
    grads = torch.autograd.grad(
        outputs=out, 
        inputs=x, 
        grad_outputs=grad_outputs,
        create_graph=True
    )[0]
    return torch.mean(grads**2)

# --- EXP3: Rotation and Losses ---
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

def geodesic_distance(R1, R2):
    R_diff = torch.bmm(R1, R2.transpose(1, 2))
    tr = R_diff.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_theta = (tr - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_theta))

def compute_frame_norm(matrices):
    norms = torch.norm(matrices, dim=1)
    return norms.mean(dim=1)
