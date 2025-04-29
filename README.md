# Fashion-MNIST ANN Classifier

This project is an Artificial Neural Network (ANN) classifier for the [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) dataset. It trains a fully-connected neural network (no CNNs) to recognize clothing item images (e.g. dress, sneaker, etc.) and then allows you to input a new image (JPEG) for the model to predict its class.

## Installation and Setup

1. **Clone the repository** (or download the project files).
2. **Install dependencies**: Ensure you have Python 3 and PyTorch installed. You can install required packages using:
   ```bash
   pip install -r requirements.txt
   ```

This will install libraries like `torch`, `torchvision`, and `Pillow` that are needed to run the code. 3. **Prepare the dataset**: The code expects the Fashion-MNIST dataset in the data/ directory. If you don't have it, set the download flag in the code or manually download the dataset:

- The training and test images (and labels) should be under data/FashionMNIST/raw/ (this is handled automatically if download=True in the script, or you can place the extracted files there).
- Example JPEG images for testing the trained model are provided in images/fashion-jpegs/ (e.g., dress1.jpg, sneaker1.jpg).

## Useage

To train the model and then classify images, simply run the Python script from the project directory:

```
python classifier.py

```

The script will load the data, train the neural network, evaluate it on the test set, and then enter an interactive loop for predictions. After training is complete, you will be prompted to enter a file path to a JPEG image:

```
Please enter a filepath:
```

Type the path to a Fashion-MNIST style image and press Enter. For example:

```
> images/fashion-jpegs/sneaker1.jpg
Classifier: sneaker
```

The model will output the predicted class (in this case, "sneaker"). You can continue entering image paths for classification. To `exit` the interactive loop, type exit and press Enter:

```
Please enter a filepath:
> exit
Exiting...
```

**Note**: Ensure that the images you provide are 28x28 px grayscale fashion items (you can use the sample images in the images/fashion-jpegs folder). The script will handle normalization and formatting of the image before prediction.

For more information on the model architecture, training process, and design decisions, see the full report in report.pdf for methodology and discussion.
