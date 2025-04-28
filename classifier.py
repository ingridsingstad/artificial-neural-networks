import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF
from tqdm import tqdm
import os
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Hyperparameters
BATCH_SIZE = 64
EPOCHS = 250
LEARNING_RATE = 0.0005

# Transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load data
train_data = datasets.FashionMNIST("data", train=True, download=False, transform=transform)
test_data = datasets.FashionMNIST("data", train=False, download=False, transform=transform)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

# Neural Network
class ANN(nn.Module):
    def __init__(self):
        super(ANN, self).__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)

        self.out = nn.Linear(64, 10)
        
        self.dropout1 = nn.Dropout(0.3)
        self.dropout2 = nn.Dropout(0.3) 

        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
   

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.leaky_relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.leaky_relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.leaky_relu(self.fc3(x))
        return self.out(x)

def train_and_evaluate():
    model = ANN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    best_accuracy = 0.0

    with open("log.txt", "a") as f:
        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0
            loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)

            for images, labels in loop:
                optimizer.zero_grad()
                output = model(images)
                loss = criterion(output, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                loop.set_postfix(loss=loss.item())

            avg_loss = total_loss / len(train_loader)
            f.write(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}\n")
            print(f"Epoch {epoch+1} complete. Avg loss: {avg_loss:.4f}")
           
            scheduler.step(avg_loss)

        # Evaluate
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total

        with open("log.txt", "a") as f:
            f.write(f"Test Accuracy: {accuracy:.2f}%\n")
            print(f"Test accuracy: {accuracy:.2f}%")

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                torch.save(model.state_dict(), "model.pth")
                f.write("Saved improved model to model.pth\n")
                print("Saved improved model to model.pth")

    return model, train_data.classes

def predict_image(model, label_map, filepath):
    try:
        img = Image.open(filepath).convert("L").resize((28, 28))
        img_tensor = TF.to_tensor(img)
        img_tensor = TF.normalize(img_tensor, [0.5], [0.5])
        img_tensor = img_tensor.unsqueeze(0)

        model.eval()
        with torch.no_grad():
            output = model(img_tensor)
            output = torch.softmax(output, dim=1) 
            _, predicted = torch.max(output.data, 1)
            label = label_map[predicted.item()]
            print(f"Classifier: {label}")
    except Exception as e:
        print(f"Error loading image: {e}")

if __name__ == "__main__":
    model, label_map = train_and_evaluate()

    print("\nTraining is done")
    print("Enter a file path to a .jpg image (type 'exit' to quit):")
    while True:
        path = input("> ")
        if path.lower() == "exit":
            print("Exiting!")
            break
        elif not path.endswith(".jpg"):
            print("Try again with a .jpg file.")
        else:
            predict_image(model, label_map, path)
