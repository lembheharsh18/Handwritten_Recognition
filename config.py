"""
config.py — Central configuration for the Digit & Symbol Recognition System.
All hyperparameters, paths, and experiment settings are defined here.
"""

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Dataset ─────────────────────────────────────────────────────────────────
IMAGE_SIZE = 28                     # All images are 28x28
NUM_DIGIT_CLASSES = 10              # 0-9
NUM_SYMBOL_CLASSES = 3              # +, -, ×
NUM_CLASSES = NUM_DIGIT_CLASSES + NUM_SYMBOL_CLASSES  # 13 total

# Class label names (index → name)
CLASS_NAMES = [str(i) for i in range(10)] + ['+', '-', '×']

# Synthetic symbol generation
SYMBOLS_TRAIN_PER_CLASS = 6000      # Training samples per symbol class
SYMBOLS_TEST_PER_CLASS = 1000       # Test samples per symbol class

# ─── MLP Configuration ──────────────────────────────────────────────────────
MLP_HIDDEN_LAYERS = [256, 128]      # Hidden layer sizes
MLP_LEARNING_RATE = 0.001           # Default learning rate
MLP_EPOCHS = 30                     # Training epochs for MLP
MLP_BATCH_SIZE = 128                # Mini-batch size
MLP_SAMPLES_PER_CLASS = 5000        # Subset size per class for MLP training (speed)

# ─── CNN Configuration ──────────────────────────────────────────────────────
CNN_EPOCHS = 15                     # Training epochs for CNN
CNN_BATCH_SIZE = 128                # Mini-batch size
CNN_LEARNING_RATE = 0.001           # Default learning rate

# ─── Experiment Definitions ─────────────────────────────────────────────────
# Each experiment is a dict with keys: name, model_type, activation, optimizer, lr
EXPERIMENTS = [
    {
        "name": "MLP-Sigmoid-SGD",
        "model_type": "mlp",
        "activation": "sigmoid",
        "optimizer": "sgd",
        "lr": 0.01,                 # SGD needs higher LR
        "epochs": MLP_EPOCHS,
    },
    {
        "name": "MLP-ReLU-SGD",
        "model_type": "mlp",
        "activation": "relu",
        "optimizer": "sgd",
        "lr": 0.01,
        "epochs": MLP_EPOCHS,
    },
    {
        "name": "MLP-Sigmoid-Adam",
        "model_type": "mlp",
        "activation": "sigmoid",
        "optimizer": "adam",
        "lr": 0.001,
        "epochs": MLP_EPOCHS,
    },
    {
        "name": "MLP-ReLU-Adam",
        "model_type": "mlp",
        "activation": "relu",
        "optimizer": "adam",
        "lr": 0.001,
        "epochs": MLP_EPOCHS,
    },
    {
        "name": "CNN-ReLU-Adam",
        "model_type": "cnn",
        "activation": "relu",
        "optimizer": "adam",
        "lr": 0.001,
        "epochs": CNN_EPOCHS,
    },
]
