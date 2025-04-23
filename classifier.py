import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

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


# Nevralt nettverk for FashionMNIST
class ANN(nn.Module):
    def __init__(self):
        super(ANN, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)   # første lag
        self.fc2 = nn.Linear(128, 64)      # skjult lag
        self.out = nn.Linear(64, 10)       # 10 output-klasser

    def forward(self, x):
        x = x.view(-1, 28*28)              # flatten input: (batch, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)                 # logits



# TESTING UNDER
if __name__ == "__main__":
    images, labels = next(iter(train_loader))
    print(f"Loaded batch of shape: {images.shape}")
    print(f"Corresponding labels: {labels[:10]}")

 # Modell, loss og optimizer
    model = ANN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Trening
    EPOCHS = 5
    with open("log.txt", "w") as f:
        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0

            for images, labels in train_loader:
                optimizer.zero_grad()
                output = model(images)
                loss = criterion(output, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            f.write(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}\n")
            print(f"Epoch {epoch+1} done. Avg loss = {avg_loss:.4f}")

    # Modell-evaluering på testsett
    model.eval()  # viktig: slå av dropout/batchnorm osv.
    correct = 0
    total = 0

    with torch.no_grad():  # deaktiver gradientberegning
        for images, labels in test_loader:
            outputs = model(images)  # modellens rå output (logits)
            _, predicted = torch.max(outputs.data, 1)  # ta indexen med høyest verdi
            total += labels.size(0)  # legg til antall labels i batchen
            correct += (predicted == labels).sum().item()  # tell hvor mange som ble riktige

    accuracy = 100 * correct / total
    with open("log.txt", "a") as f:
        f.write(f"Test Accuracy: {accuracy:.2f}%\n")
    print(f"Test accuracy: {accuracy:.2f}%")
    
# List with the classes
label_map = train_data.classes  # ['T-shirt/top', 'Trouser', ..., 'Ankle boot']

# Function to load and classify a .jpg image
def predict_image(filepath):
    try:
        # load and convert to grayscale
        img = Image.open(filepath).convert("L")  # L = 8-bit

        # Resize to 28x28 to match FashionMNIST input
        img = img.resize((28, 28))
        img_tensor = TF.to_tensor(img)  # [1, 28, 28], normalized to [0, 1]
        img_tensor = TF.normalize(img_tensor, [0.5], [0.5])  # Normaliser til [-1, 1]
        img_tensor = img_tensor.unsqueeze(0)  # batch dimension: [1, 1, 28, 28]

        # disable gradient tracking and evaluate
        model.eval()
        with torch.no_grad():
            output = model(img_tensor)
            _, predicted = torch.max(output.data, 1)
            label = label_map[predicted.item()]
            print(f"Classifier: {label}")
    except Exception as e:
        print(f"Error loading image: {e}") #handles errors


    print("\nDone!\n Hello my front-end-friends, enter a filepath :)")

while True: #loop for user input
    path = input("> ")
    if path.lower() == "exit":
        print("Exiting, bye for now!")
        break
    elif not path.endswith(".jpg"):
        print("Try again with a .jpg file.")
    else:
        predict_image(path)
