# ML1_Artificial_Neural_Networks

# FashionMNIST Classifier – Feedforward Neural Network

## Project Description

This project implements a **feedforward artificial neural network (ANN)** using PyTorch to classify grayscale 28×28 images from the [FashionMNIST dataset](https://github.com/zalandoresearch/fashion-mnist). The model is trained in a supervised learning setup and supports **interactive classification of JPEG images** provided by the user.

The project is developed as part of the **CSC3022F – Machine Learning** course at the University of Cape Town.

---

## 📁 Files Included

| File / Folder      | Description                                                   |
| ------------------ | ------------------------------------------------------------- |
| `classifier.py`    | Main script: training, evaluation, and interactive prediction |
| `log.txt`          | Contains loss per epoch and final test accuracy               |
| `requirements.txt` | Python dependencies for running the script                    |
| `README.md`        | This file – explanation and usage instructions                |
| `.gitignore`       | Ignore dataset, logs, and model outputs (not shown here)      |

**Note:** The dataset (`FashionMNIST`) and sample `.jpg` images are **not included** in the repo and must be downloaded separately.

---

## Installation

To install dependencies:

`pip install -r requirements.txt``

## How to Run

Run the full pipeline (training + evaluation + interactive mode):

`bash python classifier.py`

In the terminal:

<pre> 
Epoch 1: Loss = 0.47
...
Test Accuracy: 86.12%
Done!
Please enter a filepath: </pre>

## Interactive JPEG Prediction

After training is complete, you can input the path to a .jpg file (e.g. one of the FashionMNIST test images saved as JPEG). The model will classify the image.

<pre> 
> images/fashion-jpegs/dress1.jpg  

> Classifier: Dress  

> Type exit to quit.  
</pre>

---

## Model Summary

Key takeaways:

- Architecture: 784 → 128 → 64 → 10

- Activation: ReLU (hidden layers), raw logits (output)

- Loss: CrossEntropyLoss

- Optimizer: Adam

- Epochs: 5

- Batch size: 64

The implemented model is a _multilayer perceptron (MLP)_, also referred to as a _fully connected feedforward neural network_, which serves as a universal function approximator. It consists of an input layer of 784 units (flattened 28×28 images), two hidden layers of 128 and 64 neurons respectively, and an output layer of 10 units, corresponding to the 10 FashionMNIST classes. The model uses _ReLU (Rectified Linear Unit)_ as the activation function in hidden layers to introduce non-linearity while preserving computational efficiency. ReLU avoids vanishing gradients by maintaining non-zero derivatives for positive inputs, which was a critical improvement over earlier activations like sigmoid or tanh (Lecture 6).

The output layer does not apply a softmax transformation explicitly. Instead, the model outputs raw logits which are passed to `torch.nn.CrossEntropyLoss``, which internally applies softmax and computes the negative log-likelihood loss. This is suitable for multiclass classification where only one label is correct per input. During training, gradients are propagated using backpropagation and weights are updated via the Adam optimizer, an adaptive learning rate method that combines the benefits of RMSprop and momentum. This helps navigate complex loss surfaces by dynamically adjusting learning rates per parameter.

The model contains approximately 119,210 trainable parameters, calculated as follows:

Layer 1: (784 × 128) + 128 = 100,480

Layer 2: (128 × 64) + 64 = 8,256

Output: (64 × 10) + 10 = 650

Total: ≈ 119K parameters

While convolutional neural networks (CNNs) are often used for image tasks, the MLP performs well here due to the low-dimensionality of inputs and the clean nature of FashionMNIST. Moreover, this architecture encourages understanding of _generalization vs. capacity_ (Lecture 4 & 8): too few neurons underfit, and too many risk overfitting. The current structure was chosen based on lecture insights and empirical testing to balance these forces.

## Note on Data

To run the script, you must place the FashionMNIST dataset in the correct folder structure:

data/  
└── FashionMNIST/  
└── raw/  
├── train-images-idx3-ubyte.gz  
├── train-labels-idx1-ubyte.gz  
├── t10k-images-idx3-ubyte.gz  
└── t10k-labels-idx1-ubyte.gz

---

## Step-by-Step Development Process

1. Project Structure Setup (`init`/ `main`)

- I started by creating a clean folder structure with a `src`/ folder, a `.gitignore`, and a minimal `README.md`.

- The first commit just initialized the Git repo and helped set up reproducibility early.

- I included a `requirements.txt` file immediately to keep dependencies traceable.

2. Data Loading (`data-loading` branch)

- I downloaded the FashionMNIST dataset manually and placed it under `data/FashionMNIST/raw/`.

- I used `torchvision.datasets.FashionMNIST` with custom root and transform parameters.

- Problem: It took me a while to understand normalization — I had to look up why `transforms.Normalize((0.5,), (0.5,))` was needed to center the data around 0.

- I validated my data loading with simple batch printouts using next(iter(loader)) to inspect shape and labels.

3. Model Definition (`model-definition` branch)

- I created a subclass of `nn.Module` with two hidden layers (128 and 64 neurons) and a 10-neuron output.

- I used ReLU activations and left the output layer without softmax (since `CrossEntropyLoss` includes it).

- Problem: My first forward pass failed due to incorrect reshaping. I learned to use `.view(-1, 28*28)` to flatten inputs inside the forward() function.

4. Training Loop (`training-loop` branch)

- I wrote a full training loop using `model.train()`, `loss.backward()`, and `optimizer.step()` in batches of size 64.

- I printed and logged average epoch loss to `log.txt`.

- Problem: Forgetting to optimizer.zero_grad() caused loss to explode. I fixed this after noticing rising loss values even on simple batches.

5. Evaluation Loop (`eval-loop` branch)

- After training, I switched to model.eval() mode and used torch.no_grad() to evaluate test accuracy.

- I calculated the total number of correct predictions and wrote the accuracy to log.txt.

- Problem: I initially forgot to disable gradient computation, which made evaluation slower and used more memory. The fix was wrapping everything in with `torch.no_grad()`.

6. JPEG Prediction (`predict-jpg` branch)

- I added a loop that lets users input a `.jpg` file path to classify single images after training.

- I used `PIL` to open and resize images, converted them to tensors, and normalized them like the training data.

- Problem 1: My `.jpg` images failed at first due to shape mismatch. I had to add `.unsqueeze(0)` to simulate a batch of size 1.

- Problem 2: I also forgot `.convert("L")` in PIL, which caused RGB vs grayscale issues.

- The model eventually predicted from `.jpg` inputs with good accuracy, validating the full pipeline.

7. README + Git Management (`readme-update`)

- I updated the README.md to document every major functionality.

- I kept each step in its own branch, for example `training-loop`, `predict-jpg` to isolate changes and track progress clearly.

- This helped me debug and test each module independently, reflecting the reproducibility and modularity concepts discussed in Lecture 1.

---

## Reflections and Discussion

This project highlighted several theoretical and practical insights covered in CSC3022F:
The assigments gave me practical and theoretical insights from the lectures.

- **Gradient Descent in Practice:** Choosing Adam as the optimizer helped avoid vanishing gradients and improved convergence. Which we learned in Lecture 6 when contrasting SGD with adaptive optimizers.

- **Model Complexity vs Simplicity:** While deeper networks can overfit small datasets, the two-hidden-layer MLP made a balance between expressiveness and generalization (Lecture 4, Perceptron Theory). This became clear when overfitting wasn't observed even without regularization.

- **Normalization was essential:** The input normalization to zero mean and unit variance was critical. Without it, the model trained slowly and gave erratic outputs – something consistent with Lecture 8 on feature scaling.

- **Shape mismatches & debugging:** A recurring issue was ensuring proper tensor reshaping (x.view(-1, 28\*28)) and matching input/output dimensions, especially for .jpg inference. These bugs taught the importance of tensor dimensionality reasoning, a skill emphasized during practical sessions.

- **Interactive Inference Challenges:** Getting the JPEG inference to match the original dataset's preprocessing required attention to resizing, grayscaling, and normalization – it mimicked real-world deployment issues discussed in the context of applied ML systems in Lecture 1.

- **Branching in Git:** Working with multiple Git branches (training-loop, eval-loop, predict-jpg) helped keep the development modular and safe. This project was also a real exercise in applying reproducibility principles discussed early in the course.

---

## Developed for

University of Cape Town – CSC3022F
Machine Learning Assignment 1 (2025)
Lecturer: Francois Meyer
Student: Ingrid Talseth Singstad
