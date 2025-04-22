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

pip install -r requirements.txt

## How to Run

Run the full pipeline (training + evaluation + interactive mode):

<pre> bash python classifier.py </pre>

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

## Model Summary

Architecture: 784 → 128 → 64 → 10

Activation: ReLU (hidden layers), raw logits (output)

Loss: CrossEntropyLoss

Optimizer: Adam

Epochs: 5

Batch size: 64

## Note on Data

To run the script, you must place the FashionMNIST dataset in the correct folder structure:

data/
└── FashionMNIST/
└── raw/
├── train-images-idx3-ubyte.gz
├── train-labels-idx1-ubyte.gz
├── t10k-images-idx3-ubyte.gz
└── t10k-labels-idx1-ubyte.gz

## Reflections and Discussion

This project highlighted several theoretical and practical insights covered in CSC3022F:
The assigments gave me practical and theoretical insights from the lectures.

- **Gradient Descent in Practice:** Choosing Adam as the optimizer helped avoid vanishing gradients and improved convergence. Which we learned in Lecture 6 when contrasting SGD with adaptive optimizers.

- **Model Complexity vs Simplicity:** While deeper networks can overfit small datasets, the two-hidden-layer MLP made a balance between expressiveness and generalization (Lecture 4, Perceptron Theory). This became clear when overfitting wasn't observed even without regularization.

- **Normalization was essential:** The input normalization to zero mean and unit variance was critical. Without it, the model trained slowly and gave erratic outputs – something consistent with Lecture 8 on feature scaling.

- **Shape mismatches & debugging:** A recurring issue was ensuring proper tensor reshaping (x.view(-1, 28\*28)) and matching input/output dimensions, especially for .jpg inference. These bugs taught the importance of tensor dimensionality reasoning, a skill emphasized during practical sessions.

- **Interactive Inference Challenges:** Getting the JPEG inference to match the original dataset's preprocessing required attention to resizing, grayscaling, and normalization – it mimicked real-world deployment issues discussed in the context of applied ML systems in Lecture 1.

- **Branching in Git:** Working with multiple Git branches (training-loop, eval-loop, predict-jpg) helped keep the development modular and safe. This project was also a real exercise in applying reproducibility principles discussed early in the course.

## Developed for

University of Cape Town – CSC3022F
Machine Learning Assignment 1 (2025)
Lecturer: Francois Meyer
Student: [Your Name]

```

```
