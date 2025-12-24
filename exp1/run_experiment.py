import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
import numpy as np
import os
import glob
from common.models import SimpleClassifier, CanonicalizerImage as Canonicalizer
from common.datasets import RotatedMNIST

# Settings
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSIFIER_PATH = 'exp1/models/mnist_classifier.pth'

def load_classifier():
    if not os.path.exists(CLASSIFIER_PATH):
        raise FileNotFoundError("Please run train_classifier.py first!")
    model = SimpleClassifier().to(DEVICE)
    model.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=DEVICE))
    model.eval()
    return model

def compute_empirical_lipschitz(model, x, epsilon=1e-3):
    model.eval()
    x = x.clone().detach()
    noise = torch.randn_like(x) * epsilon
    x_perturbed = x + noise
    
    out = model(x)
    out_perturbed = model(x_perturbed)
    
    diff_input = torch.norm(noise.view(x.shape[0], -1), dim=1)
    diff_output = torch.norm((out - out_perturbed).view(x.shape[0], -1), dim=1)
    return (diff_output / (diff_input + 1e-8)).mean().item()

def run_evaluation():
    print("--- Loading Evaluator ---")
    classifier = load_classifier()
    test_loader = DataLoader(RotatedMNIST(train=False), batch_size=64, shuffle=False)
    criterion = nn.MSELoss()
    
    model_files = glob.glob("exp1/models/alpha_*.pth") + glob.glob("exp1/models/alpha_unbounded.pth")
    results = {}
    lip_scores_dict = {eps: [] for eps in [1e-3, 1e-2, 1e-1]}

    for path in model_files:
        filename = os.path.basename(path)
        if filename == "alpha_unbounded.pth":
            alpha = None
            name = "alpha_unbounded"
        else:
            alpha_str = filename[len("alpha_"):-len(".pth")]
            try:
                alpha = float(alpha_str)
            except ValueError:
                print(f"Skipping {filename} (Invalid alpha value)")
                continue
            name = f"alpha_{alpha}"

        print(f"Evaluating {name}...")

        model = Canonicalizer(alpha=alpha).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()

        mse_scores = []
        correct_class = 0
        total_samples = 0

        with torch.no_grad():
            for rot_img, target_img, labels in test_loader:
                rot_img, target_img, labels = rot_img.to(DEVICE), target_img.to(DEVICE), labels.to(DEVICE)

                output = model(rot_img)

                mse_scores.append(criterion(output, target_img).item())
                for eps in lip_scores_dict:
                    lip_scores_dict[eps].append(compute_empirical_lipschitz(model, rot_img, epsilon=eps))

                preds = classifier(output).argmax(dim=1)
                correct_class += (preds == labels).sum().item()
                total_samples += labels.size(0)

        results[name] = {
            'mse': np.mean(mse_scores),
            'lipschitz': {eps: np.mean(lip_scores_dict[eps]) for eps in lip_scores_dict},
            'acc': 100.0 * correct_class / total_samples
        }

    w_name = 20
    w_mse = 10
    w_acc = 10
    w_lip = 13
    print("\n")
    header_base = f"{'Model':<{w_name}} | {'MSE':>{w_mse}} | {'Acc':>{w_acc}} | "
    header_lips = " | ".join([f"{f'Lip ({eps})':>{w_lip}}" for eps in lip_scores_dict])
    full_header = header_base + header_lips

    total_width = len(full_header)

    print("=" * total_width)
    print(full_header)
    print("-" * total_width)

    for name, m in results.items():
        mse_val = f"{m['mse']:.5f}"
        acc_val = f"{m['acc']:.2f}%"
        row_base = f"{name:<{w_name}} | {mse_val:>{w_mse}} | {acc_val:>{w_acc}} | "
        lip_vals = [f"{m['lipschitz'][eps]:.5f}" for eps in lip_scores_dict]
        row_lips = " | ".join([f"{val:>{w_lip}}" for val in lip_vals])
        
        print(row_base + row_lips)
    print("=" * total_width)

if __name__ == "__main__":
    run_evaluation()