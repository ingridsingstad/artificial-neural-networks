# Fashion-MNIST ANN Classifier

A fully connected artificial neural network for classifying clothing images from the Fashion-MNIST dataset.

The project uses PyTorch to train and evaluate a feed-forward neural network on 28 × 28 grayscale images. After training, the program enters an interactive prediction mode where the user can provide a JPEG image and receive a predicted clothing class.

This project was developed as part of the CSC5032Z Machine Learning course at the University of Cape Town.

## Results

The final model achieved a test accuracy of approximately **90.49%** on the Fashion-MNIST test set.

During training, the average training loss decreased from approximately `0.52` in the first epoch to approximately `0.30` after five epochs.

The model was improved through experimentation with:

- Network depth and number of neurons
- Learning rate
- Batch size
- Dropout
- Optimizer choice
- Learning-rate scheduling

## Model Architecture

The classifier is a fully connected feed-forward artificial neural network.

```text
Input image: 28 × 28 pixels
        ↓
Flatten layer
        ↓
784 input features
        ↓
Linear layer: 784 → 128
ReLU activation
Dropout: 0.5
        ↓
Linear layer: 128 → 64
ReLU activation
Dropout: 0.5
        ↓
Linear layer: 64 → 10
        ↓
Output logits
```

The architecture can be summarized as:

```text
784 → 128 → 64 → 10
```

The input image is flattened from a `28 × 28` matrix into a vector containing `784` pixel values.

The two hidden layers use the Rectified Linear Unit, or ReLU, activation function:

```text
ReLU(x) = max(0, x)
```

ReLU introduces non-linearity into the network, allowing it to learn more complex patterns than a purely linear model.

Dropout is applied after both hidden layers during training. With a dropout probability of `0.5`, half of the hidden neurons are randomly disabled during each training pass. This acts as a form of regularization and helps reduce overfitting.

The output layer contains ten logits, one for each Fashion-MNIST class. PyTorch's `CrossEntropyLoss` is used during training. This loss function internally applies softmax and calculates the cross-entropy loss between the predicted logits and the correct class labels.

## Dataset

The project uses the [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist).

Fashion-MNIST contains:

- 60,000 training images
- 10,000 test images
- 10 clothing categories
- Grayscale images with a resolution of 28 × 28 pixels

The original training dataset is divided into training and validation sets. The validation set is used to monitor model performance and support hyperparameter tuning.

## Classes

The model predicts one of the following ten classes:

| Label | Class |
|---:|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Image Preprocessing

Fashion-MNIST images are converted into PyTorch tensors and normalized using:

```python
transforms.Normalize((0.5,), (0.5,))
```

This transforms pixel values from the original `[0, 1]` range to approximately `[-1, 1]`.

Normalization gives the network inputs with a consistent scale, which can improve training stability and convergence.

JPEG images submitted through the interactive prediction mode are processed using the same steps as the training data:

1. Convert the image to grayscale
2. Resize it to 28 × 28 pixels
3. Convert it to a PyTorch tensor
4. Normalize it to the `[-1, 1]` range
5. Add a batch dimension
6. Pass it through the trained network

## Training Configuration

The final training configuration used the following hyperparameters:

| Parameter | Value |
|---|---:|
| Input size | 784 |
| First hidden layer | 128 neurons |
| Second hidden layer | 64 neurons |
| Output size | 10 classes |
| Activation function | ReLU |
| Dropout probability | 0.5 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Optimizer | AdamW |
| Loss function | CrossEntropyLoss |
| Scheduler | StepLR |
| Training device | CPU |

AdamW was selected because it uses adaptive learning rates and decouples weight decay from the parameter update.

A learning rate of `0.001` provided stable convergence. A larger learning rate of `0.01` caused unstable training, while a smaller learning rate of `0.0003` converged more slowly.

A StepLR learning-rate scheduler was also tested. It reduced the learning rate during training, although its effect was limited because the model was trained for relatively few epochs.

## Project Structure

The repository should have a structure similar to the following:

```text
.
├── classifier.py
├── requirements.txt
├── README.md
├── report.pdf
├── data/
│   └── FashionMNIST/
└── images/
    └── fashion-jpegs/
```

The exact structure may vary depending on how the dataset and example images are stored.

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-name>
```

Replace `<repository-url>` and `<repository-name>` with the URL and folder name of this repository.

### 2. Create a virtual environment

Creating a virtual environment is recommended to avoid conflicts with other Python packages.

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

The main dependencies include:

- PyTorch
- torchvision
- Pillow

## Dataset Setup

The code expects the Fashion-MNIST dataset to be stored in the `data/` directory.

The dataset can be downloaded automatically using torchvision:

```python
datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)
```

When `download=True`, the dataset is downloaded automatically the first time the program runs.

The downloaded files will normally be placed under:

```text
data/FashionMNIST/
```

Example JPEG images for testing the trained model can be stored under:

```text
images/fashion-jpegs/
```

## Usage

Run the classifier from the project directory:

```bash
python classifier.py
```

Depending on your Python installation, you may need to use:

```bash
python3 classifier.py
```

The program will:

1. Load the Fashion-MNIST dataset
2. Create the neural network
3. Train the model
4. Evaluate the model on the test dataset
5. Enter an interactive image-classification loop

After training is complete, the program will prompt you to enter a file path:

```text
Please enter a filepath:
```

Enter the path to a JPEG image:

```text
> images/fashion-jpegs/sneaker1.jpg
Classifier: sneaker
```

The program will preprocess the image and output the predicted class.

You can continue entering image paths until you exit the program.

To stop the interactive loop, type:

```text
exit
```

Example:

```text
Please enter a filepath:
> exit
Exiting...
```

## Example Output

A typical run may look similar to this:

```text
Epoch 1/5 - Training loss: 0.52
Epoch 2/5 - Training loss: 0.39
Epoch 3/5 - Training loss: 0.35
Epoch 4/5 - Training loss: 0.32
Epoch 5/5 - Training loss: 0.30

Test accuracy: 90.49%

Please enter a filepath:
> images/fashion-jpegs/dress1.jpg
Classifier: dress

Please enter a filepath:
> images/fashion-jpegs/sneaker2.jpg
Classifier: sneaker

Please enter a filepath:
> exit
Exiting...
```

The exact loss values and accuracy may vary between runs because neural-network training includes random weight initialization, random mini-batch ordering, and dropout.

## Hyperparameter Experiments

Several configurations were tested during development.

### Number of hidden layers

A model with one hidden layer:

```text
784 → 128 → 10
```

trained quickly but reached a lower validation accuracy.

The final two-hidden-layer model:

```text
784 → 128 → 64 → 10
```

achieved approximately two to three percentage points higher validation accuracy.

### Number of neurons

The following hidden-layer sizes were tested:

```text
64 → 32
128 → 64
256 → 128
```

The smaller network had insufficient capacity and achieved lower accuracy.

The larger network produced only marginal accuracy improvements and showed slightly more overfitting.

The `128 → 64` configuration provided a good balance between model capacity, computational cost, and generalization.

### Learning rate

The following learning rates were tested:

```text
0.01
0.001
0.0003
```

A learning rate of `0.01` was too high and caused unstable training.

A learning rate of `0.0003` converged successfully but more slowly.

A learning rate of `0.001` produced the most stable and effective training process.

### Batch size

Batch sizes of `32`, `64`, and `128` were compared.

A batch size of `32` produced noisier gradient updates, while a batch size of `128` did not provide a meaningful accuracy improvement.

A batch size of `64` was selected as a balance between training stability and computational efficiency.

### Dropout

The model was tested with:

- No dropout
- Dropout probability of 0.2
- Dropout probability of 0.5

Without dropout, the model achieved higher training accuracy but lower validation accuracy, indicating overfitting.

A dropout probability of `0.5` produced the best validation performance.

### Optimizer

Stochastic gradient descent with momentum was tested as a baseline:

```text
momentum = 0.9
```

The final model used AdamW because it converged more reliably and achieved better overall performance.

## Limitations

The model is trained specifically on Fashion-MNIST images.

Fashion-MNIST images are:

- Grayscale
- Centered
- Low resolution
- Displayed on a simple background
- Similar in scale and orientation

As a result, the classifier may not perform well on ordinary photographs taken with a phone or camera.

A real-world photograph may contain:

- Complex backgrounds
- Multiple objects
- Different lighting conditions
- Different image orientations
- Different object sizes
- Shadows and visual noise
- Colors that were not present in the training data

This creates a distribution shift between the Fashion-MNIST training data and real-world input images.

For the most reliable predictions, use images that resemble the original Fashion-MNIST format: one centered clothing item on a simple background.

The model is also a fully connected neural network rather than a convolutional neural network. A convolutional neural network would normally be more suitable for image classification because it can preserve and learn spatial relationships between nearby pixels.

The fully connected architecture was used to explore the principles of artificial neural networks, forward propagation, backpropagation, regularization, optimization, and hyperparameter tuning.

## Challenges

Two important challenges encountered during development were tensor-shape mismatches and training instability.

### Tensor-shape mismatches

The original image tensors had the shape:

```text
28 × 28
```

However, the first fully connected layer expected an input vector containing `784` values.

The images therefore had to be flattened before entering the network:

```python
x = x.view(-1, 28 * 28)
```

Single-image predictions also required an additional batch dimension.

### Training stability

An excessively large learning rate caused the training loss to fluctuate instead of decreasing consistently.

Reducing the learning rate to `0.001` resulted in smoother convergence.

Dropout made the training loss slightly noisier because different neurons were disabled during each training pass. However, it improved validation performance and reduced overfitting.

Monitoring both training loss and validation accuracy was important for detecting these issues.

## Possible Improvements

Possible future improvements include:

- Saving and loading trained model weights
- Separating training and prediction into different scripts
- Adding command-line arguments
- Supporting GPU acceleration
- Adding a confusion matrix
- Reporting precision, recall, and F1-score per class
- Visualizing training and validation loss
- Adding early stopping
- Using a convolutional neural network
- Adding automated tests
- Improving error handling for invalid file paths
- Supporting additional image formats
- Creating a graphical user interface or web application

A confusion matrix would be particularly useful for identifying classes that the model frequently confuses, such as shirts, coats, pullovers, and T-shirts.

## Report

A more detailed explanation of the methodology, architecture, training procedure, experiments, results, and challenges is available in the accompanying report:

[Read the full report](./ML1.pdf)

## License

This repository is intended as an educational machine-learning project.

Before adding an open-source license, make sure that publishing and redistributing the assignment code is permitted under the relevant university and course regulations.
