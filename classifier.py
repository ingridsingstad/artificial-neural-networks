import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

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

    # Seting the model in evaluation mode
    model.eval()  #  turing off dropout and batchnorm
    correct = 0 #counters
    total = 0

    with torch.no_grad():  # diable gradient tracking for interference 
        for images, labels in test_loader:
            outputs = model(images)  # raw output scores
            _, predicted = torch.max(outputs.data, 1)  # pick highets score each input
            total += labels.size(0)  
            correct += (predicted == labels).sum().item()  # total number of correct prediction

    accuracy = 100 * correct / total # accuracy as percentage
    with open("log.txt", "a") as f: #send the result to the log.txt file
        f.write(f"Test Accuracy: {accuracy:.2f}%\n")
    print(f"Test accuracy: {accuracy:.2f}%") # printing the result to the console as well
    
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
