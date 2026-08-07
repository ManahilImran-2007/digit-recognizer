# Digit Recognizer — Built From Scratch in NumPy

A neural network that recognizes handwritten digits (0–9), trained from raw math — no PyTorch, no TensorFlow, no autograd. Every forward pass, every gradient, and every weight update was implemented by hand in NumPy, then exported to run live in the browser.

**Try it live:** (https://manahilimran-2007.github.io/digit-recognizer/)

---

## What this is

This project trains a small neural network on the MNIST dataset (60,000 labeled images of handwritten digits) to classify digits 0–9, then re-implements the trained model's forward pass in plain JavaScript so it runs entirely client-side — draw a digit in the browser, and it predicts live, with no server involved.

The goal wasn't just to get a working classifier. It was to actually implement backpropagation by hand — forward pass, loss, gradients, and weight updates — instead of calling a library that does it for you.

## How it works

**1. Data**
MNIST: 70,000 images of handwritten digits, each 28×28 pixels (784 numbers when flattened), split into 60,000 training / 10,000 test images.

**2. Architecture**
A simple 2-layer network:
- Input layer: 784 neurons (one per pixel)
- Hidden layer: 64 neurons, ReLU activation
- Output layer: 10 neurons, softmax activation (one probability per digit)

**3. Training**
- Forward pass: matrix multiply → ReLU → matrix multiply → softmax
- Loss: cross-entropy
- Backward pass: gradients derived by hand using the chain rule, propagated backward through both layers
- Optimization: plain gradient descent, 200 epochs, learning rate 0.5

Training climbed from ~10% accuracy (random guessing) to **~92% test accuracy** on unseen data.

**4. Browser demo**
The trained weight matrices (`W1`, `b1`, `W2`, `b2`) were exported and the exact same forward-pass math — matrix multiply, ReLU, softmax — was rebuilt in JavaScript. The canvas downsamples your drawing to a 28×28 pixel grid (matching MNIST's format) before feeding it through the network.

## Tools and concepts used

| Tool | Purpose |
|---|---|
| Python + NumPy | Model training, all matrix math |
| Google Colab | Notebook environment for training |
| HTML / CSS / JavaScript | Browser demo, live inference |
| GitHub Pages | Hosting |

**Math concepts:** linear algebra (matrix multiplication), activation functions (ReLU, softmax), cross-entropy loss, calculus (derivatives, the chain rule), backpropagation, gradient descent, train/test splitting for generalization.

## Known limitations

- ~92% test accuracy — solid for a from-scratch, single-hidden-layer network, but not state-of-the-art
- The model noticeably struggles with the digit **8** more than others. Likely causes: mouse-drawn strokes are thicker and less centered than MNIST's pre-processed images, and 8's two overlapping loops make it visually closer to 0, 3, and 9 than most other digits are to each other
- A single 64-neuron hidden layer limits how much fine detail the model can capture — more neurons, more layers, or data augmentation (rotated/shifted training images) would likely close this gap

## Files in this repo

- `index.html` — the live browser demo
- `digit_recognizer_training.ipynb` — the full training notebook (data loading, model, training loop, evaluation, weight export)

## Running the notebook yourself

Open `digit_recognizer_training.ipynb` in Google Colab, run all cells top to bottom. Takes a few minutes end to end, including downloading MNIST.
