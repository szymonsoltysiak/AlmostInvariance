from torch.utils.data import Dataset
from torchvision import datasets, transforms

class RotatedMNIST(Dataset):
    def __init__(self, root='./data', train=False):
        self.mnist = datasets.MNIST(root, train=train, download=True, transform=transforms.ToTensor())
    def __len__(self): return len(self.mnist)
    def __getitem__(self, idx):
        img, label = self.mnist[idx]
        angle = np.random.uniform(0, 360)
        img_rotated = TF.rotate(img, angle)
        return img_rotated, img, label