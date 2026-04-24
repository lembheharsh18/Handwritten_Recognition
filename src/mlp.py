"""
mlp.py — Custom Multi-Layer Perceptron from Scratch (Step 2)

Built using ONLY numpy. Supports:
  - Modular activation functions (ReLU, Sigmoid)
  - Multiple optimizers (SGD, Adam)
  - Mini-batch training with validation tracking
  - He/Xavier weight initialization
"""

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def sigmoid(z):
    """Numerically stable sigmoid activation."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(a):
    """Derivative of sigmoid given the activated output a = sigmoid(z)."""
    return a * (1.0 - a)


def relu(z):
    """ReLU activation."""
    return np.maximum(0, z)


def relu_derivative(a):
    """Derivative of ReLU given pre-activation z stored as a > 0 mask."""
    return (a > 0).astype(np.float64)


def softmax(z):
    """Numerically stable softmax."""
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# Map activation names to (function, derivative) pairs
ACTIVATIONS = {
    'sigmoid': (sigmoid, sigmoid_derivative),
    'relu': (relu, relu_derivative),
}


# ═══════════════════════════════════════════════════════════════════════════════
# MLP CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class MLP:
    """
    Multi-Layer Perceptron implemented from scratch with numpy.

    Args:
        layer_sizes: list of ints, e.g. [784, 256, 128, 13]
        activation: 'relu' or 'sigmoid' for hidden layers
        optimizer: 'sgd' or 'adam'
        lr: learning rate
    """

    def __init__(self, layer_sizes, activation='relu', optimizer='adam', lr=0.001):
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes) - 1  # number of weight matrices
        self.lr = lr
        self.optimizer_name = optimizer

        # Get activation function and its derivative
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {activation}. Use 'relu' or 'sigmoid'.")
        self.act_fn, self.act_deriv = ACTIVATIONS[activation]
        self.activation_name = activation

        # Initialize weights and biases
        self.weights = []
        self.biases = []
        self._init_weights()

        # Initialize optimizer state
        self._init_optimizer()

    def _init_weights(self):
        """Initialize weights using He (ReLU) or Xavier (Sigmoid) initialization."""
        rng = np.random.default_rng(42)
        for i in range(self.num_layers):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]

            if self.activation_name == 'relu':
                # He initialization
                std = np.sqrt(2.0 / fan_in)
            else:
                # Xavier/Glorot initialization
                std = np.sqrt(2.0 / (fan_in + fan_out))

            W = rng.normal(0, std, (fan_in, fan_out))
            b = np.zeros((1, fan_out))
            self.weights.append(W)
            self.biases.append(b)

    def _init_optimizer(self):
        """Initialize optimizer-specific state variables."""
        if self.optimizer_name == 'adam':
            self.t = 0  # timestep
            self.beta1 = 0.9
            self.beta2 = 0.999
            self.epsilon = 1e-8
            # First and second moment estimates for weights and biases
            self.m_w = [np.zeros_like(w) for w in self.weights]
            self.v_w = [np.zeros_like(w) for w in self.weights]
            self.m_b = [np.zeros_like(b) for b in self.biases]
            self.v_b = [np.zeros_like(b) for b in self.biases]

    # ─── Forward Pass ────────────────────────────────────────────────────────

    def forward(self, X):
        """
        Forward propagation through all layers.

        Returns:
            activations: list of activations for each layer (including input)
            pre_activations: list of Z values before activation
        """
        activations = [X]
        pre_activations = []

        for i in range(self.num_layers):
            Z = activations[-1] @ self.weights[i] + self.biases[i]
            pre_activations.append(Z)

            if i == self.num_layers - 1:
                # Output layer: softmax
                A = softmax(Z)
            else:
                # Hidden layer: chosen activation
                A = self.act_fn(Z)

            activations.append(A)

        return activations, pre_activations

    # ─── Loss ────────────────────────────────────────────────────────────────

    @staticmethod
    def cross_entropy_loss(y_pred, y_true):
        """Compute categorical cross-entropy loss."""
        eps = 1e-12
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]
        return loss

    # ─── Backward Pass ───────────────────────────────────────────────────────

    def backward(self, activations, pre_activations, y_true):
        """
        Backpropagation: compute gradients for all weights and biases.

        Returns:
            grad_weights: list of weight gradients
            grad_biases:  list of bias gradients
        """
        m = y_true.shape[0]
        grad_weights = [None] * self.num_layers
        grad_biases = [None] * self.num_layers

        # Output layer gradient (softmax + cross-entropy simplifies to y_pred - y_true)
        delta = activations[-1] - y_true  # (m, num_classes)

        for i in range(self.num_layers - 1, -1, -1):
            # Gradient for weights and biases at layer i
            grad_weights[i] = (activations[i].T @ delta) / m
            grad_biases[i] = np.sum(delta, axis=0, keepdims=True) / m

            if i > 0:
                # Propagate delta to previous layer
                delta = delta @ self.weights[i].T
                # Apply activation derivative (use pre_activations for ReLU)
                if self.activation_name == 'relu':
                    delta = delta * relu_derivative(pre_activations[i - 1])
                else:
                    delta = delta * sigmoid_derivative(activations[i])

        return grad_weights, grad_biases

    # ─── Weight Update ───────────────────────────────────────────────────────

    def update_weights(self, grad_weights, grad_biases):
        """Update weights and biases using the selected optimizer."""
        if self.optimizer_name == 'sgd':
            self._update_sgd(grad_weights, grad_biases)
        elif self.optimizer_name == 'adam':
            self._update_adam(grad_weights, grad_biases)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_name}")

    def _update_sgd(self, grad_w, grad_b):
        """Standard Stochastic Gradient Descent."""
        for i in range(self.num_layers):
            self.weights[i] -= self.lr * grad_w[i]
            self.biases[i] -= self.lr * grad_b[i]

    def _update_adam(self, grad_w, grad_b):
        """Adam optimizer with bias correction."""
        self.t += 1
        for i in range(self.num_layers):
            # Update first moment (mean of gradients)
            self.m_w[i] = self.beta1 * self.m_w[i] + (1 - self.beta1) * grad_w[i]
            self.m_b[i] = self.beta1 * self.m_b[i] + (1 - self.beta1) * grad_b[i]
            # Update second moment (mean of squared gradients)
            self.v_w[i] = self.beta2 * self.v_w[i] + (1 - self.beta2) * grad_w[i] ** 2
            self.v_b[i] = self.beta2 * self.v_b[i] + (1 - self.beta2) * grad_b[i] ** 2
            # Bias correction
            m_w_hat = self.m_w[i] / (1 - self.beta1 ** self.t)
            m_b_hat = self.m_b[i] / (1 - self.beta1 ** self.t)
            v_w_hat = self.v_w[i] / (1 - self.beta2 ** self.t)
            v_b_hat = self.v_b[i] / (1 - self.beta2 ** self.t)
            # Update
            self.weights[i] -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + self.epsilon)
            self.biases[i] -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)

    # ─── Training ────────────────────────────────────────────────────────────

    def train(self, X_train, y_train, X_val, y_val, epochs=30, batch_size=128):
        """
        Train the MLP with mini-batch gradient descent.

        Args:
            X_train, y_train: training data (flat, one-hot)
            X_val, y_val: validation data (flat, one-hot)
            epochs: number of training epochs
            batch_size: mini-batch size

        Returns:
            history: dict with 'train_loss', 'val_loss', 'val_accuracy' per epoch
        """
        n = X_train.shape[0]
        history = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}
        rng = np.random.default_rng(123)

        for epoch in range(epochs):
            # Shuffle training data
            perm = rng.permutation(n)
            X_shuffled = X_train[perm]
            y_shuffled = y_train[perm]

            epoch_loss = 0.0
            num_batches = 0

            # Mini-batch training
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # Forward
                activations, pre_activations = self.forward(X_batch)
                batch_loss = self.cross_entropy_loss(activations[-1], y_batch)
                epoch_loss += batch_loss
                num_batches += 1

                # Backward
                grad_w, grad_b = self.backward(activations, pre_activations, y_batch)

                # Update
                self.update_weights(grad_w, grad_b)

            # Epoch metrics
            avg_loss = epoch_loss / num_batches
            val_acts, _ = self.forward(X_val)
            val_loss = self.cross_entropy_loss(val_acts[-1], y_val)
            val_preds = np.argmax(val_acts[-1], axis=1)
            val_true = np.argmax(y_val, axis=1)
            val_acc = np.mean(val_preds == val_true)

            history['train_loss'].append(avg_loss)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_acc)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    Epoch {epoch+1:3d}/{epochs} | "
                      f"Train Loss: {avg_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Val Acc: {val_acc:.4f}")

        return history

    # ─── Prediction ──────────────────────────────────────────────────────────

    def predict(self, X):
        """Return predicted class indices for input X."""
        activations, _ = self.forward(X)
        return np.argmax(activations[-1], axis=1)

    def predict_proba(self, X):
        """Return predicted probabilities for input X."""
        activations, _ = self.forward(X)
        return activations[-1]
