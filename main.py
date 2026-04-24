"""
main.py — Entry Point for the Digit & Symbol Recognition Pipeline

Orchestrates the full pipeline:
  1. Load & preprocess data (MNIST + synthetic symbols)
  2. Run all experiments (MLP variants + CNN)
  3. Evaluate & generate plots/reports

Usage:
  python main.py                          # Run full pipeline with defaults
  python main.py --mlp-epochs 10          # Override MLP epochs
  python main.py --cnn-epochs 5           # Override CNN epochs
  python main.py --skip-mlp               # Skip MLP experiments
  python main.py --skip-cnn               # Skip CNN experiment
"""

import argparse
import time
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.data_loader import load_merged_dataset
from src.trainer import run_all_experiments
from src.evaluator import evaluate_all


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Robust Handwritten Digit & Symbol Recognition System"
    )
    parser.add_argument('--mlp-epochs', type=int, default=None,
                        help=f'Override MLP training epochs (default: {config.MLP_EPOCHS})')
    parser.add_argument('--cnn-epochs', type=int, default=None,
                        help=f'Override CNN training epochs (default: {config.CNN_EPOCHS})')
    parser.add_argument('--skip-mlp', action='store_true',
                        help='Skip all MLP experiments')
    parser.add_argument('--skip-cnn', action='store_true',
                        help='Skip the CNN experiment')
    return parser.parse_args()


def main():
    """Run the full recognition pipeline."""
    args = parse_args()

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  Robust Handwritten Digit & Symbol Recognition System    ║")
    print("║  Classes: 0-9, +, -, ×  (13 total)                      ║")
    print("╚" + "═" * 58 + "╝\n")

    total_start = time.time()

    # ─── Step 1: Data Loading ────────────────────────────────────────────
    data = load_merged_dataset()

    # ─── Step 2-4: Filter experiments ────────────────────────────────────
    experiments = config.EXPERIMENTS.copy()

    if args.skip_mlp:
        experiments = [e for e in experiments if e['model_type'] != 'mlp']
        print("\n  ⚠ Skipping MLP experiments")

    if args.skip_cnn:
        experiments = [e for e in experiments if e['model_type'] != 'cnn']
        print("\n  ⚠ Skipping CNN experiment")

    if not experiments:
        print("\n  ✗ No experiments to run! Remove --skip flags.")
        sys.exit(1)

    print(f"\n  Running {len(experiments)} experiment(s):")
    for e in experiments:
        print(f"    • {e['name']}")

    # ─── Run Experiments ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEPS 2-4: Training & Experimentation")
    print("=" * 60)

    results = run_all_experiments(
        data,
        experiments=experiments,
        mlp_epochs=args.mlp_epochs,
        cnn_epochs=args.cnn_epochs
    )

    # ─── Step 5: Evaluation ──────────────────────────────────────────────
    evaluate_all(results, data)

    # ─── Done ────────────────────────────────────────────────────────────
    total_time = time.time() - total_start
    print(f"\n  Total pipeline time: {total_time:.1f}s")
    print("\n  All results saved to:", config.RESULTS_DIR)
    print("  Done! ✓\n")


if __name__ == "__main__":
    main()
