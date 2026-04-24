"""
trainer.py — Experimentation & Training Pipeline (Step 4)

Runs all experiments defined in config.EXPERIMENTS:
  1. MLP-Sigmoid-SGD
  2. MLP-ReLU-SGD
  3. MLP-Sigmoid-Adam
  4. MLP-ReLU-Adam
  5. CNN-ReLU-Adam

Collects training histories for comparative evaluation.
"""

import numpy as np
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.data_loader import subsample_dataset
from src.mlp import MLP
from src.cnn import build_cnn, compile_cnn, train_cnn


def run_all_experiments(data, experiments=None, mlp_epochs=None, cnn_epochs=None):
    """
    Run all experiments and collect results.

    Args:
        data: dict from load_merged_dataset()
        experiments: list of experiment configs (defaults to config.EXPERIMENTS)
        mlp_epochs: override MLP epochs (or None to use config)
        cnn_epochs: override CNN epochs (or None to use config)

    Returns:
        results: dict mapping experiment name → {history, model, duration, model_type}
    """
    if experiments is None:
        experiments = config.EXPERIMENTS

    # Prepare MLP subset
    print("\n  Preparing MLP training subset...")
    X_mlp_train, y_mlp_train, y_mlp_train_raw = subsample_dataset(
        data['X_train_flat'], data['y_train'], data['y_train_raw'],
        config.MLP_SAMPLES_PER_CLASS
    )
    # Use full test set for validation (but flat format)
    X_mlp_val = data['X_test_flat']
    y_mlp_val = data['y_test']
    print(f"  MLP subset: {X_mlp_train.shape[0]} train, {X_mlp_val.shape[0]} val")

    # CNN uses full dataset
    X_cnn_train = data['X_train_2d']
    y_cnn_train = data['y_train']
    X_cnn_val = data['X_test_2d']
    y_cnn_val = data['y_test']
    print(f"  CNN dataset: {X_cnn_train.shape[0]} train, {X_cnn_val.shape[0]} val")

    results = {}

    for i, exp in enumerate(experiments):
        name = exp['name']
        print(f"\n{'='*60}")
        print(f"  EXPERIMENT {i+1}/{len(experiments)}: {name}")
        print(f"{'='*60}")
        print(f"  Model: {exp['model_type'].upper()} | "
              f"Activation: {exp['activation']} | "
              f"Optimizer: {exp['optimizer']} | "
              f"LR: {exp['lr']}")

        start_time = time.time()

        if exp['model_type'] == 'mlp':
            epochs = mlp_epochs if mlp_epochs is not None else exp['epochs']
            layer_sizes = [784] + config.MLP_HIDDEN_LAYERS + [config.NUM_CLASSES]

            model = MLP(
                layer_sizes=layer_sizes,
                activation=exp['activation'],
                optimizer=exp['optimizer'],
                lr=exp['lr']
            )

            print(f"  Architecture: {layer_sizes}")
            print(f"  Training for {epochs} epochs...\n")

            history = model.train(
                X_mlp_train, y_mlp_train,
                X_mlp_val, y_mlp_val,
                epochs=epochs,
                batch_size=config.MLP_BATCH_SIZE
            )

        elif exp['model_type'] == 'cnn':
            epochs = cnn_epochs if cnn_epochs is not None else exp['epochs']

            model = build_cnn(
                input_shape=(28, 28, 1),
                num_classes=config.NUM_CLASSES,
                activation=exp['activation']
            )
            model = compile_cnn(model, optimizer=exp['optimizer'], lr=exp['lr'])

            print(f"\n  Training CNN for {epochs} epochs...\n")
            model.summary()

            history, model = train_cnn(
                model, X_cnn_train, y_cnn_train,
                X_cnn_val, y_cnn_val,
                epochs=epochs,
                batch_size=config.CNN_BATCH_SIZE
            )

        else:
            raise ValueError(f"Unknown model type: {exp['model_type']}")

        duration = time.time() - start_time

        results[name] = {
            'history': history,
            'model': model,
            'model_type': exp['model_type'],
            'duration': duration,
            'config': exp,
        }

        final_acc = history['val_accuracy'][-1]
        final_loss = history['val_loss'][-1]
        print(f"\n  ✓ {name} complete in {duration:.1f}s | "
              f"Final Val Acc: {final_acc:.4f} | Val Loss: {final_loss:.4f}")

    return results
