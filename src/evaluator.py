"""
evaluator.py — Evaluation & Deliverables (Step 5)

Generates comparative plots, classification reports, and confusion matrices
for all experimental configurations.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════

def plot_training_curves(results, save_dir=None):
    """
    Plot Training Loss vs. Epochs and Validation Accuracy vs. Epochs
    for all experiments on shared figures.

    Args:
        results: dict from run_all_experiments()
        save_dir: directory to save plots (defaults to config.RESULTS_DIR)
    """
    if save_dir is None:
        save_dir = config.RESULTS_DIR

    # Color palette for experiments
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#f39c12']
    markers = ['o', 's', '^', 'D', 'v']

    names = list(results.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Training Curves — All Experiments", fontsize=14, fontweight='bold')

    for i, name in enumerate(names):
        h = results[name]['history']
        epochs = range(1, len(h['train_loss']) + 1)
        c = colors[i % len(colors)]
        m = markers[i % len(markers)]

        # Training Loss
        ax1.plot(epochs, h['train_loss'], color=c, marker=m, markersize=3,
                 linewidth=1.5, label=name, alpha=0.85)

        # Validation Accuracy
        ax2.plot(epochs, h['val_accuracy'], color=c, marker=m, markersize=3,
                 linewidth=1.5, label=name, alpha=0.85)

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss vs. Epochs')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Accuracy')
    ax2.set_title('Validation Accuracy vs. Epochs')
    ax2.legend(fontsize=8, loc='lower right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Training curves saved to {path}")


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_dir=None):
    """
    Plot and save a confusion matrix heatmap.

    Args:
        y_true: true labels (integer)
        y_pred: predicted labels (integer)
        title: plot title
        save_dir: directory to save plot
    """
    if save_dir is None:
        save_dir = config.RESULTS_DIR

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=config.CLASS_NAMES,
                yticklabels=config.CLASS_NAMES,
                ax=ax, linewidths=0.5)

    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Confusion matrix saved to {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def generate_classification_report(y_true, y_pred, model_name, save_dir=None):
    """
    Generate and save a classification report (precision, recall, F1).

    Args:
        y_true: true labels (integer)
        y_pred: predicted labels (integer)
        model_name: name of the model for the report header
        save_dir: directory to save report
    """
    if save_dir is None:
        save_dir = config.RESULTS_DIR

    report = classification_report(
        y_true, y_pred,
        target_names=config.CLASS_NAMES,
        digits=4
    )

    header = f"Classification Report — {model_name}"
    full_report = f"{'='*60}\n{header}\n{'='*60}\n\n{report}"

    print(f"\n{full_report}")

    path = os.path.join(save_dir, "classification_report.txt")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(full_report)
    print(f"  ✓ Classification report saved to {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def generate_summary_table(results, save_dir=None):
    """
    Generate a summary table comparing all experiments.

    Args:
        results: dict from run_all_experiments()
        save_dir: directory to save summary
    """
    if save_dir is None:
        save_dir = config.RESULTS_DIR

    lines = []
    lines.append("=" * 80)
    lines.append("EXPERIMENT SUMMARY")
    lines.append("=" * 80)
    lines.append(f"{'Experiment':<25} {'Type':<6} {'Final Val Acc':>14} "
                 f"{'Final Val Loss':>15} {'Time (s)':>10}")
    lines.append("-" * 80)

    best_name = None
    best_acc = -1

    for name, res in results.items():
        h = res['history']
        acc = h['val_accuracy'][-1]
        loss = h['val_loss'][-1]
        dur = res['duration']
        mtype = res['model_type'].upper()

        lines.append(f"{name:<25} {mtype:<6} {acc:>14.4f} {loss:>15.4f} {dur:>10.1f}")

        if acc > best_acc:
            best_acc = acc
            best_name = name

    lines.append("-" * 80)
    lines.append(f"\n★ Best model: {best_name} (Val Accuracy: {best_acc:.4f})")
    lines.append("")

    summary = "\n".join(lines)
    print(f"\n{summary}")

    path = os.path.join(save_dir, "summary.txt")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(summary)
    print(f"  ✓ Summary saved to {path}")

    return best_name


# ═══════════════════════════════════════════════════════════════════════════════
# FULL EVALUATION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_all(results, data):
    """
    Run the complete evaluation pipeline:
      1. Plot training curves for all experiments
      2. Generate summary table
      3. Identify best model
      4. Generate confusion matrix and classification report for best model

    Args:
        results: dict from run_all_experiments()
        data: dict from load_merged_dataset()
    """
    print("\n" + "=" * 60)
    print("STEP 5: Evaluation & Deliverables")
    print("=" * 60)

    # 1. Training curves
    print("\n[1/4] Plotting training curves...")
    plot_training_curves(results)

    # 2. Summary table
    print("\n[2/4] Generating summary table...")
    best_name = generate_summary_table(results)

    # 3. Get predictions from best model
    print(f"\n[3/4] Generating confusion matrix for best model: {best_name}")
    best = results[best_name]

    if best['model_type'] == 'mlp':
        y_pred = best['model'].predict(data['X_test_flat'])
    else:
        # CNN prediction
        y_pred_proba = best['model'].predict(data['X_test_2d'], verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)

    y_true = data['y_test_raw'].astype(int)

    plot_confusion_matrix(y_true, y_pred,
                          title=f"Confusion Matrix — {best_name}")

    # 4. Classification report
    print(f"\n[4/4] Generating classification report for: {best_name}")
    generate_classification_report(y_true, y_pred, best_name)

    print("\n" + "=" * 60)
    print("  ✓ All evaluation deliverables generated in results/")
    print("=" * 60)
