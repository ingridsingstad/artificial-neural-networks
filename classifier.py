import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Hyperparameters
BATCH_SIZE = 64 # number og images in each mini batch

# Transformasjoner
transform = transforms.Compose([
    transforms.ToTensor(),                  # Konverter PIL-image to tensor [0-1]
    transforms.Normalize((0.5,), (0.5,))    # Normalize input tp  [-1, 1] -> grayscale
])

# Downloading the data if its not stored locally
train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=False, # I have already downloaded it from Amathuba
    transform=transform
)

test_data = datasets.FashionMNIST( #same thing here
    root="data",
    train=False,
    download=False,
    transform=transform
)

# making DataLoaders, into batches and shuffeling
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

# Test
if __name__ == "__main__":
    images, labels = next(iter(train_loader))
    print(f"Loaded batch of shape: {images.shape}")
    print(f"Corresponding labels: {labels[:10]}")
