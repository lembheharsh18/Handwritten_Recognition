# Robust Handwritten Digit & Symbol Recognition System

A classification system for handwritten digits (0–9) and mathematical operators (+, -, ×) using a **from-scratch numpy MLP** and a **TensorFlow/Keras CNN**.

## Features

- **13-class classification**: digits 0–9 plus math symbols +, -, ×
- **Custom MLP** (numpy only): modular activation functions (ReLU/Sigmoid), swappable optimizers (SGD/Adam)
- **Keras CNN**: Conv2D → BatchNorm → MaxPooling architecture with Dropout
- **Automated experiments**: 5 configurations compared side-by-side
- **Full evaluation**: training curves, confusion matrix, classification report

## Project Structure

```
Digit_Recognition/
├── main.py              # Entry point — runs full pipeline
├── config.py            # Hyperparameters & experiment definitions
├── requirements.txt     # Dependencies
├── README.md            # This file
├── src/
│   ├── data_loader.py   # MNIST + synthetic symbol generation
│   ├── mlp.py           # Custom numpy MLP (from scratch)
│   ├── cnn.py           # TensorFlow/Keras CNN
│   ├── trainer.py       # Experiment runner
│   └── evaluator.py     # Plots, reports, confusion matrix
├── data/                # Auto-generated data cache
└── results/             # Auto-generated outputs
    ├── sample_images.png
    ├── training_curves.png
    ├── confusion_matrix.png
    ├── classification_report.txt
    └── summary.txt
```

## Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

**Requirements**: Python 3.10+, numpy, tensorflow (≥2.20), matplotlib, scikit-learn, scipy, seaborn

## Usage

### Run Full Pipeline (default)
```bash
python main.py
```

### Custom Epochs
```bash
python main.py --mlp-epochs 10 --cnn-epochs 5
```

### Quick Test Run
```bash
python main.py --mlp-epochs 2 --cnn-epochs 2
```

### Skip Specific Models
```bash
python main.py --skip-mlp    # Only run CNN
python main.py --skip-cnn    # Only run MLP experiments
```

## Experiments

| # | Name | Model | Activation | Optimizer |
|---|------|-------|------------|-----------|
| 1 | MLP-Sigmoid-SGD | Custom MLP | Sigmoid | SGD |
| 2 | MLP-ReLU-SGD | Custom MLP | ReLU | SGD |
| 3 | MLP-Sigmoid-Adam | Custom MLP | Sigmoid | Adam |
| 4 | MLP-ReLU-Adam | Custom MLP | ReLU | Adam |
| 5 | CNN-ReLU-Adam | Keras CNN | ReLU | Adam |

## Outputs

All outputs are saved to the `results/` directory:

- **`sample_images.png`** — Grid of sample images per class (visual sanity check)
- **`training_curves.png`** — Training loss and validation accuracy across all experiments
- **`confusion_matrix.png`** — Heatmap for the best-performing model
- **`classification_report.txt`** — Per-class precision, recall, F1-score
- **`summary.txt`** — Comparison table of all experiments

## Configuration

Edit `config.py` to customize:
- Hidden layer sizes, learning rates, batch sizes
- Number of synthetic symbol samples
- MLP data subset size (for faster training)
- Add/remove experiments from the `EXPERIMENTS` list

## Math Symbol Generation

Since math symbols aren't part of MNIST, the system generates **synthetic handwritten-style symbols** using:
- Random rotation (±15°)
- Random translation (±3px)
- Stroke thickness variation via Gaussian blur
- Additive Gaussian noise
- Random intensity scaling

This produces realistic variation without requiring external dataset downloads.
