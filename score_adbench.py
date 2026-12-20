"""
score_adbench.py
================
Score all datasets in a prepared ADBench testbed with the 297-model
standard pool and write one score CSV per dataset.

This is the second step in the ADBench integration pipeline:

    Step 1:  python prepare_adbench.py          (download + convert .npz)
    Step 2:  python score_adbench.py ...         (THIS script)
    Step 3:  python calculate_metrics.py ...     (compute ap_full.csv)
    Step 4:  python run_ampod.py

Output for each dataset:
    {testbed}/standard_pool/scores/{name}.csv
        no header, shape (n_samples, n_models), column order = models.txt

Usage examples:
    python score_adbench.py --testbed dataset/adbench_classical
    python score_adbench.py --testbed dataset/adbench_classical --n-jobs 8 --skip-existing

Options:
    --testbed PATH       Path to the testbed directory (required).
    --pool-name NAME     Pool subdirectory name (default: standard_pool).
    --n-jobs INT         Parallel workers for joblib (default: 4).
    --skip-existing      Skip datasets whose score CSV already exists.
    --datasets NAMES     Comma-separated subset of dataset names to process.
                         Useful for resuming after partial failures.
"""

import argparse
import os
import sys
import time
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

# Project scoring utilities (shared with generate_adbench_adv.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.scoring import run_all_models


def load_models(models_file: str) -> list:
    """Read models.txt and return a list of model-spec strings."""
    with open(models_file) as f:
        return [line.strip() for line in f if line.strip()]


def load_X(x_path: str) -> np.ndarray:
    """Load an _X.csv file (no header, comma-separated floats)."""
    return np.loadtxt(x_path, delimiter=",", dtype=np.float32, ndmin=2)


def score_testbed(testbed_path: str, pool_name: str, n_jobs: int,
                  skip_existing: bool, dataset_subset=None):
    """
    Score every dataset in datasets.txt and write scores to
    {testbed_path}/{pool_name}/scores/{name}.csv.
    """
    datasets_file = os.path.join(testbed_path, "datasets.txt")
    data_dir      = os.path.join(testbed_path, "data")
    models_file   = os.path.join(testbed_path, pool_name, "models.txt")
    scores_dir    = os.path.join(testbed_path, pool_name, "scores")

    # --- Validate ---
    for path, label in [
        (testbed_path,    "testbed directory"),
        (datasets_file,   "datasets.txt"),
        (data_dir,        "data/ directory"),
        (models_file,     "models.txt"),
    ]:
        if not os.path.exists(path):
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            sys.exit(1)

    os.makedirs(scores_dir, exist_ok=True)

    # --- Load manifest ---
    with open(datasets_file) as f:
        all_datasets = [line.strip() for line in f if line.strip()]

    if dataset_subset:
        requested = set(dataset_subset)
        all_datasets = [d for d in all_datasets if d in requested]
        missing = requested - set(all_datasets)
        if missing:
            print(f"WARNING: requested datasets not in testbed: {missing}",
                  file=sys.stderr)

    models = load_models(models_file)
    n_models = len(models)

    testbed_name = os.path.basename(testbed_path.rstrip("/"))
    print(f"Scoring testbed : {testbed_name}")
    print(f"Pool            : {pool_name}  ({n_models} models)")
    print(f"Datasets        : {len(all_datasets)}")
    print(f"Workers         : {n_jobs}")
    print(f"Scores dir      : {scores_dir}")
    print(f"Skip existing   : {skip_existing}")
    print()

    failed = []
    skipped = 0

    for name in tqdm(all_datasets, desc="Scoring datasets"):
        score_path = os.path.join(scores_dir, f"{name}.csv")

        if skip_existing and os.path.exists(score_path):
            skipped += 1
            continue

        x_path = os.path.join(data_dir, f"{name}_X.csv")
        if not os.path.exists(x_path):
            print(f"\n  [SKIP] Missing X file: {x_path}", file=sys.stderr)
            failed.append(name)
            continue

        try:
            t0 = time.perf_counter()
            X = load_X(x_path)
            scores = run_all_models(X, models, n_jobs=n_jobs)
            elapsed = time.perf_counter() - t0

            with TemporaryDirectory(dir=scores_dir) as staging_dir:
                staged_path = os.path.join(staging_dir, "scores.csv")
                np.savetxt(staged_path, scores, delimiter=",", fmt="%.8f")
                os.replace(staged_path, score_path)
            tqdm.write(
                f"  {name:45s}  n={X.shape[0]:6d}  d={X.shape[1]:4d}  "
                f"shape={scores.shape}  ({elapsed:.1f}s)"
            )
        except Exception as exc:
            print(f"\n  [ERROR] {name}: {exc}", file=sys.stderr)
            failed.append(name)

    print()
    total = len(all_datasets)
    done  = total - len(failed) - skipped
    print(f"Done    : {done}/{total}")
    print(f"Skipped : {skipped}/{total}  (already existed)")
    print(f"Failed  : {len(failed)}/{total}")
    if failed:
        sys.exit(f"Failed datasets: {failed}")

    print()
    print("Next step:")
    print(f"  python calculate_metrics.py --testbed {testbed_path} "
          f"--pool-name {pool_name}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Score ADBench testbed datasets with the 297-model pool.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--testbed", type=str, required=True,
        help="Path to the testbed directory (e.g. dataset/adbench_classical).",
    )
    parser.add_argument(
        "--pool-name", type=str, default="standard_pool",
        help="Model pool subdirectory name (default: standard_pool).",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=4,
        help="Parallel workers for joblib (default: 4).",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip datasets whose score CSV already exists.",
    )
    parser.add_argument(
        "--datasets", type=str, default=None,
        help="Comma-separated list of dataset names to process (default: all).",
    )
    args = parser.parse_args()

    # Resolve path relative to script directory if not absolute
    testbed_path = args.testbed
    if not os.path.isabs(testbed_path):
        testbed_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), testbed_path
        )

    dataset_subset = None
    if args.datasets:
        dataset_subset = [d.strip() for d in args.datasets.split(",") if d.strip()]

    score_testbed(
        testbed_path=testbed_path,
        pool_name=args.pool_name,
        n_jobs=args.n_jobs,
        skip_existing=args.skip_existing,
        dataset_subset=dataset_subset,
    )


if __name__ == "__main__":
    main()
