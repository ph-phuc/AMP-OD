"""
Calculate Metrics
==================
Calculate performance metrics from pre-computed anomaly scores.

This script reads anomaly scores from a testbed (e.g., dataset/adbench_adv/standard_pool/scores/)
and calculates performance metrics:
  - Average Precision (AP)
  - ROC-AUC

Usage:
    python calculate_metrics.py --testbed dataset/adbench_adv --pool-name standard_pool

Output:
    dataset/adbench_adv/standard_pool/metrics/
        ap_full.csv         - AP matrix (datasets x models)
        roc_auc_full.csv    - ROC-AUC matrix
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)
from tqdm import tqdm

from utils.labels import binary_labels

# Metrics to calculate
METRICS = ['ap', 'roc_auc']


def calculate_metrics(y_true, scores):
    """
    Calculate all metrics for a single dataset.

    Args:
        y_true: Ground truth labels (n_samples,)
        scores: Anomaly scores matrix (n_samples, n_models)

    Returns:
        Dictionary mapping metric names to arrays of shape (n_models,)
    """
    if len(y_true) != scores.shape[0]:
        raise ValueError(f"{len(y_true)} labels but {scores.shape[0]} score rows")
    y_true = binary_labels(y_true)
    if np.unique(y_true).size != 2:
        raise ValueError("ROC-AUC requires both inliers (0) and outliers (1)")
    if not np.isfinite(scores).all():
        raise ValueError("score matrix contains NaN or infinity")

    metrics_dict = {metric: [] for metric in METRICS}
    for column in scores.T:
        metrics_dict['ap'].append(average_precision_score(y_true, column))
        metrics_dict['roc_auc'].append(roc_auc_score(y_true, column))

    return metrics_dict


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Calculate metrics from anomaly scores",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("--testbed", type=str, required=True,
                        help="Path to testbed directory (e.g., dataset/adbench_adv)")
    parser.add_argument("--pool-name", type=str, default="standard_pool",
                        help="Model pool name (default: standard_pool)")
    parser.add_argument("--decimals", type=int, default=4,
                        help="Decimal places of the saved metrics (default: 4)")
    args = parser.parse_args()

    testbed_path = args.testbed
    pool_name = args.pool_name

    # Paths
    data_dir = os.path.join(testbed_path, "data")
    scores_dir = os.path.join(testbed_path, pool_name, "scores")
    metrics_dir = os.path.join(testbed_path, pool_name, "metrics")
    datasets_file = os.path.join(testbed_path, "datasets.txt")
    models_file = os.path.join(testbed_path, pool_name, "models.txt")

    # Validate paths
    if not os.path.exists(testbed_path):
        print(f"ERROR: Testbed not found: {testbed_path}")
        sys.exit(1)

    if not os.path.exists(scores_dir):
        print(f"ERROR: Scores directory not found: {scores_dir}")
        print(f"Run score_adbench.py (or generate_adbench_adv.py) first to generate scores.")
        sys.exit(1)

    if not os.path.exists(datasets_file):
        print(f"ERROR: datasets.txt not found: {datasets_file}")
        sys.exit(1)

    # Create metrics output directory
    os.makedirs(metrics_dir, exist_ok=True)

    # Load dataset list
    with open(datasets_file) as f:
        datasets = [line.strip() for line in f if line.strip()]

    print(f"Testbed: {testbed_path}")
    print(f"Pool: {pool_name}")
    print(f"Datasets: {len(datasets)}")
    print(f"Output: {metrics_dir}")
    print()

    # Load model list for column names
    model_names = None
    if os.path.exists(models_file):
        with open(models_file) as f:
            model_names = [line.strip() for line in f if line.strip()]
        print(f"Models: {len(model_names)}")
    else:
        print(f"WARNING: models.txt not found, will use numeric column names")
    print()

    # Storage for all metrics
    all_metrics = {metric: {} for metric in METRICS}

    # Process each dataset
    failed = 0
    for dataset_name in tqdm(datasets, desc="Calculating metrics"):
        y_path = os.path.join(data_dir, f"{dataset_name}_y.csv")
        scores_path = os.path.join(scores_dir, f"{dataset_name}.csv")
        if not os.path.exists(y_path) or not os.path.exists(scores_path):
            print(f"  [SKIP] Missing y or scores file: {dataset_name}")
            failed += 1
            continue

        try:
            labels = pd.read_csv(y_path, header=None, skip_blank_lines=False)
            if labels.shape[1] != 1:
                raise ValueError(f"expected one label column, found {labels.shape[1]}")
            y = labels.iloc[:, 0].to_numpy()
            scores = pd.read_csv(scores_path, header=None).to_numpy(dtype=np.float64)

            # Calculate metrics
            metrics_dict = calculate_metrics(y, scores)

            # Store results
            for metric_name, values in metrics_dict.items():
                all_metrics[metric_name][dataset_name] = values

        except Exception as e:
            print(f"  [ERROR] Failed to process {dataset_name}: {e}", file=sys.stderr)
            failed += 1

    print()
    print(f"Processed: {len(datasets) - failed}/{len(datasets)} datasets")
    print(f"Failed: {failed}")
    print()

    if failed:
        sys.exit("Metrics were not saved because some datasets failed.")

    # Save metric matrices
    print("Saving metric matrices...")
    print(f"Rounding to {args.decimals} decimal places")
    for metric_name, results_dict in all_metrics.items():
        if not results_dict:
            print(f"  [SKIP] {metric_name}: No results")
            continue

        # Create DataFrame
        df = pd.DataFrame.from_dict(results_dict, orient='index', columns=model_names)
        df.index.name = 'Dataset'

        # Equal AP values after rounding share a rank during evaluation.
        df = df.round(args.decimals)

        # Save to CSV
        output_path = os.path.join(metrics_dir, f"{metric_name}_full.csv")
        df.to_csv(output_path)

        # Print statistics
        mean_val = df.values.mean()
        std_val = df.values.std()
        print(f"  ✓ {metric_name:12s}: {output_path}")
        print(f"      Mean = {mean_val:.4f}, Std = {std_val:.4f}, Shape = {df.shape}")

    print()
    print("=" * 70)
    print("Metrics calculation complete!")
    print(f"Results saved to: {metrics_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
