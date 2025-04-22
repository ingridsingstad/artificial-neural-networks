import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Hyperparameters
BATCH_SIZE = 64

# Transformasjoner
transform = transforms.Compose([
    transforms.ToTensor(),                  # Konverter til tensor
    transforms.Normalize((0.5,), (0.5,))    # Normaliser til [-1, 1]
])

# Last trenings- og testdatasett
train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=False,
    transform=transform
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=False,
    transform=transform
)

# Lag DataLoaders
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

# Test at det fungerer
if __name__ == "__main__":
    images, labels = next(iter(train_loader))
    print(f"Loaded batch of shape: {images.shape}")
    print(f"Corresponding labels: {labels[:10]}")
