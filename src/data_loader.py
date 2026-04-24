"""
data_loader.py — Data Preparation & Loading (Step 1)

Loads MNIST digits (0-9), generates synthetic handwritten math symbols (+, -, ×),
merges them into a unified dataset, and provides preprocessed outputs for both
the MLP (flattened) and CNN (2D) architectures.
"""

import numpy as np
from scipy.ndimage import rotate, shift, gaussian_filter
import os
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ═══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC SYMBOL GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def _draw_plus(size=28):
    """Draw a base '+' symbol on a 28x28 canvas."""
    img = np.zeros((size, size), dtype=np.float64)
    cx = size // 2
    t = 2
    img[cx - t:cx + t, 5:size - 5] = 1.0
    img[5:size - 5, cx - t:cx + t] = 1.0
    return img


def _draw_minus(size=28):
    """Draw a base '-' symbol on a 28x28 canvas."""
    img = np.zeros((size, size), dtype=np.float64)
    cx = size // 2
    t = 2
    img[cx - t:cx + t, 5:size - 5] = 1.0
    return img


def _draw_times(size=28):
    """Draw a base '×' (multiplication cross) symbol on a 28x28 canvas."""
    img = np.zeros((size, size), dtype=np.float64)
    for i in range(6, size - 6):
        j = 6 + (i - 6)
        k = size - 7 - (i - 6)
        for dt in range(-1, 2):
            if 0 <= j + dt < size:
                img[i, j + dt] = 1.0
            if 0 <= k + dt < size:
                img[i, k + dt] = 1.0
    return img


def _augment_symbol(base_img, rng):
    """Apply random augmentations to simulate handwritten variation."""
    img = base_img.copy()
    angle = rng.uniform(-15, 15)
    img = rotate(img, angle, reshape=False, order=1, mode='constant', cval=0.0)
    dx, dy = rng.uniform(-3, 3), rng.uniform(-3, 3)
    img = shift(img, [dy, dx], order=1, mode='constant', cval=0.0)
    sigma = rng.uniform(0.5, 1.5)
    img = gaussian_filter(img, sigma=sigma)
    if img.max() > 0:
        img = img / img.max()
    img *= rng.uniform(0.6, 1.0)
    img = img + rng.normal(0, 0.05, img.shape)
    return np.clip(img, 0, 1)


def generate_synthetic_symbols(n_train_per_class, n_test_per_class, seed=42):
    """Generate synthetic handwritten-style math symbols (+, -, ×)."""
    rng = np.random.default_rng(seed)
    drawers = [_draw_plus, _draw_minus, _draw_times]
    labels = [10, 11, 12]
    tr_imgs, tr_lbls, te_imgs, te_lbls = [], [], [], []

    for drawer, label in zip(drawers, labels):
        base = drawer()
        for _ in range(n_train_per_class):
            tr_imgs.append(_augment_symbol(base, rng))
            tr_lbls.append(label)
        for _ in range(n_test_per_class):
            te_imgs.append(_augment_symbol(base, rng))
            te_lbls.append(label)

    return (np.array(tr_imgs), np.array(tr_lbls, dtype=np.int64),
            np.array(te_imgs), np.array(te_lbls, dtype=np.int64))


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET LOADING & MERGING
# ═══════════════════════════════════════════════════════════════════════════════

def load_mnist():
    """Load MNIST via TensorFlow/Keras, normalize to [0,1]."""
    from tensorflow.keras.datasets import mnist
    (X_tr, y_tr), (X_te, y_te) = mnist.load_data()
    return X_tr.astype(np.float64) / 255.0, y_tr, X_te.astype(np.float64) / 255.0, y_te


def load_merged_dataset():
    """Load MNIST + synthetic symbols, merge, preprocess, return dict."""
    print("=" * 60)
    print("STEP 1: Data Preparation & Loading")
    print("=" * 60)

    print("\n[1/4] Loading MNIST dataset...")
    Xd_tr, yd_tr, Xd_te, yd_te = load_mnist()
    print(f"  MNIST train: {Xd_tr.shape}, test: {Xd_te.shape}")

    print("\n[2/4] Generating synthetic math symbols (+, -, ×)...")
    Xs_tr, ys_tr, Xs_te, ys_te = generate_synthetic_symbols(
        config.SYMBOLS_TRAIN_PER_CLASS, config.SYMBOLS_TEST_PER_CLASS)
    print(f"  Symbols train: {Xs_tr.shape}, test: {Xs_te.shape}")

    print("\n[3/4] Merging datasets...")
    X_train = np.concatenate([Xd_tr, Xs_tr])
    y_train = np.concatenate([yd_tr, ys_tr])
    X_test = np.concatenate([Xd_te, Xs_te])
    y_test = np.concatenate([yd_te, ys_te])

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]
    perm = rng.permutation(len(X_test))
    X_test, y_test = X_test[perm], y_test[perm]

    print(f"  Merged train: {X_train.shape} ({len(X_train)} samples)")
    print(f"  Merged test:  {X_test.shape} ({len(X_test)} samples)")

    print("\n[4/4] Preprocessing...")
    X_tr_flat = X_train.reshape(len(X_train), -1)
    X_te_flat = X_test.reshape(len(X_test), -1)
    X_tr_2d = X_train.reshape(-1, 28, 28, 1).astype(np.float32)
    X_te_2d = X_test.reshape(-1, 28, 28, 1).astype(np.float32)

    y_tr_oh = np.zeros((len(y_train), config.NUM_CLASSES))
    y_tr_oh[np.arange(len(y_train)), y_train.astype(int)] = 1.0
    y_te_oh = np.zeros((len(y_test), config.NUM_CLASSES))
    y_te_oh[np.arange(len(y_test)), y_test.astype(int)] = 1.0

    _save_sample_grid(X_train, y_train)

    return {
        'X_train_flat': X_tr_flat, 'X_test_flat': X_te_flat,
        'X_train_2d': X_tr_2d, 'X_test_2d': X_te_2d,
        'y_train': y_tr_oh, 'y_test': y_te_oh,
        'y_train_raw': y_train, 'y_test_raw': y_test,
    }


def subsample_dataset(X, y, y_raw, samples_per_class):
    """Create a balanced subset with samples_per_class per class."""
    indices = []
    rng = np.random.default_rng(42)
    for c in range(config.NUM_CLASSES):
        ci = np.where(y_raw == c)[0]
        chosen = rng.choice(ci, size=min(len(ci), samples_per_class), replace=False)
        indices.append(chosen)
    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices], y_raw[indices]


def _save_sample_grid(X_train, y_train):
    """Save a grid of sample images for visual inspection."""
    fig, axes = plt.subplots(3, 13, figsize=(16, 4))
    fig.suptitle("Sample Images per Class", fontsize=12, fontweight='bold')
    for ci in range(config.NUM_CLASSES):
        imgs = X_train[y_train == ci]
        for row in range(3):
            ax = axes[row, ci]
            if row < len(imgs):
                ax.imshow(imgs[row], cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            if row == 0:
                ax.set_title(config.CLASS_NAMES[ci], fontsize=9)
    plt.tight_layout()
    path = os.path.join(config.RESULTS_DIR, "sample_images.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✓ Sample images saved to {path}")
