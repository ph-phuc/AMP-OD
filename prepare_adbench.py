"""
prepare_adbench.py
==================
Download ADBench .npz files (if missing) and convert them into the
project's standard testbed layout under dataset/:

    dataset/adbench_classical/   47 tabular datasets (ADBench "Classical")

Each testbed gets the standard structure expected by run_ampod.py:

    dataset/{testbed}/
        datasets.txt
        data/{name}_X.csv          no header, float (%.8f)
        data/{name}_y.csv          no header, integer 0/1
        standard_pool/
            models.txt             copy of model_pools/standard_pool.txt

After this script, run:
    python score_adbench.py  --testbed dataset/adbench_classical
    python calculate_metrics.py --testbed dataset/adbench_classical

Usage:
    python prepare_adbench.py [--skip-download] [--dry-run]

Options:
    --skip-download   Skip downloading .npz files (use if already present).
    --dry-run         Print what would be done without writing any files.
    --cap-n INT       Max samples per dataset for Classical (default: 10000).
                      ADBench's own protocol caps large Classical datasets at 10k.
    --seed INT        Random seed for stratified subsampling (default: 42).
"""

import argparse
import os
import shutil
import sys

import numpy as np
from sklearn.model_selection import train_test_split

from utils.labels import binary_labels

# ---------------------------------------------------------------------------
#  Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
ADBENCH_ROOT = os.path.join(SCRIPT_DIR, "external_reference", "ADBench")
DATASETS_DIR = os.path.join(ADBENCH_ROOT, "adbench", "datasets")
POOL_FILE    = os.path.join(SCRIPT_DIR, "model_pools", "standard_pool.txt")
DATASET_ROOT = os.path.join(SCRIPT_DIR, "dataset")

# ---------------------------------------------------------------------------
#  Classical dataset name mapping
#  ADBench stores files as "{index}_{name}.npz".
#  We strip the numeric prefix so dataset ids are plain names (e.g. "cardio").
# ---------------------------------------------------------------------------


def strip_index_prefix(stem: str) -> str:
    """'6_cardio' -> 'cardio';  '4_breastw' -> 'breastw'."""
    parts = stem.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        return parts[1]
    return stem


# ---------------------------------------------------------------------------
#  Core helpers
# ---------------------------------------------------------------------------

def load_npz(path: str):
    """Load an ADBench .npz file and return (X, y) as numpy arrays."""
    data = np.load(path, allow_pickle=True)
    X = data["X"].astype(np.float64)
    y = binary_labels(data["y"])
    if len(y) != len(X):
        raise ValueError(f"{len(y)} labels but {len(X)} feature rows")
    return X, y


def stratified_subsample(X: np.ndarray, y: np.ndarray,
                          cap: int, seed: int) -> tuple:
    """
    Stratified subsample to at most `cap` samples.
    Preserves the inlier/outlier ratio as closely as possible.
    Returns (X_sub, y_sub).
    """
    n = len(y)
    if n <= cap:
        return X, y
    keep_ratio = cap / n
    _, idx_keep = train_test_split(
        np.arange(n),
        test_size=keep_ratio,
        stratify=y,
        random_state=seed,
    )
    idx_keep = np.sort(idx_keep)
    return X[idx_keep], y[idx_keep]


def write_dataset(testbed_data_dir: str, name: str,
                  X: np.ndarray, y: np.ndarray, dry_run: bool):
    """Write {name}_X.csv and {name}_y.csv to testbed_data_dir."""
    x_path = os.path.join(testbed_data_dir, f"{name}_X.csv")
    y_path = os.path.join(testbed_data_dir, f"{name}_y.csv")
    if dry_run:
        print(f"    [dry-run] would write {x_path}  shape={X.shape}")
        print(f"    [dry-run] would write {y_path}  outliers={y.sum()}/{len(y)}")
        return
    os.makedirs(testbed_data_dir, exist_ok=True)
    np.savetxt(x_path, X, delimiter=",", fmt="%.8f")
    np.savetxt(y_path, y.reshape(-1, 1), delimiter=",", fmt="%d")


def build_testbed(testbed_name: str, npz_dir: str, dataset_items: list,
                  cap_n: int, seed: int, dry_run: bool):
    """
    Convert a list of (dataset_id, npz_path) pairs into the project layout.

    dataset_items: list of (name_str, full_npz_path)
    """
    testbed_dir   = os.path.join(DATASET_ROOT, testbed_name)
    data_dir      = os.path.join(testbed_dir, "data")
    pool_dir      = os.path.join(testbed_dir, "standard_pool")
    datasets_file = os.path.join(testbed_dir, "datasets.txt")
    models_dst    = os.path.join(pool_dir, "models.txt")

    print(f"\n{'='*60}")
    print(f"Building testbed: {testbed_name}  ({len(dataset_items)} datasets)")
    print(f"  -> {testbed_dir}")

    if not dry_run:
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(pool_dir, exist_ok=True)

    names_written = []
    failed = []

    for name, npz_path in sorted(dataset_items, key=lambda t: t[0]):
        try:
            X, y = load_npz(npz_path)
            n_orig = len(y)

            # Classical cap at 10k (ADBench's own protocol)
            if cap_n and len(y) > cap_n:
                X, y = stratified_subsample(X, y, cap_n, seed)
                cap_note = f"  (subsampled {n_orig} -> {len(y)})"
            else:
                cap_note = ""

            n_out = y.sum()
            print(f"  {name:40s}  n={len(y):6d}  d={X.shape[1]:4d}  "
                  f"outliers={n_out:5d} ({100*n_out/len(y):.1f}%){cap_note}")

            write_dataset(data_dir, name, X, y, dry_run)
            names_written.append(name)

        except Exception as exc:
            print(f"  [ERROR] {name}: {exc}", file=sys.stderr)
            failed.append(name)

    if failed:
        sys.exit(f"Failed datasets: {failed}")

    # datasets.txt
    if not dry_run:
        with open(datasets_file, "w") as f:
            for n in sorted(names_written):
                f.write(n + "\n")
        print(f"\n  Written datasets.txt  ({len(names_written)} entries)")
    else:
        print(f"\n  [dry-run] would write datasets.txt with {len(names_written)} entries")

    # Copy standard_pool.txt -> standard_pool/models.txt
    if not dry_run:
        shutil.copy2(POOL_FILE, models_dst)
        print(f"  Copied models.txt from {POOL_FILE}")
    else:
        print(f"  [dry-run] would copy {POOL_FILE} -> {models_dst}")

    print(f"  Done: {len(names_written)} ok, {len(failed)} failed.")
    return names_written


# ---------------------------------------------------------------------------
#  Dataset discovery
# ---------------------------------------------------------------------------

def discover_classical(npz_dir: str) -> list:
    """Return list of (name, path) for all Classical .npz files."""
    classical_dir = os.path.join(npz_dir, "Classical")
    if not os.path.isdir(classical_dir):
        return []
    items = []
    for fname in os.listdir(classical_dir):
        if not fname.endswith(".npz"):
            continue
        stem = fname[:-4]
        name = strip_index_prefix(stem)
        items.append((name, os.path.join(classical_dir, fname)))
    return items


# ---------------------------------------------------------------------------
#  Download
# ---------------------------------------------------------------------------

def download_datasets():
    """
    Download ADBench .npz files using the bundled ADBench utility.
    Files are placed under external_reference/ADBench/adbench/datasets/.
    """
    print("Downloading ADBench datasets...")
    print(f"  Target: {DATASETS_DIR}")
    sys.path.insert(0, ADBENCH_ROOT)
    try:
        from adbench.myutils import Utils
        Utils().download_datasets(repo="github")
    except Exception as exc:
        print(f"  [ERROR] GitHub download failed ({exc}), trying jihulab...",
              file=sys.stderr)
        try:
            from adbench.myutils import Utils
            Utils().download_datasets(repo="jihulab")
        except Exception as exc2:
            print(f"  [ERROR] jihulab download also failed: {exc2}", file=sys.stderr)
            print("  Please download manually from "
                  "https://github.com/Minqi824/ADBench/tree/main/adbench/datasets "
                  f"and place the Classical .npz files under {DATASETS_DIR}/Classical/",
                  file=sys.stderr)
            sys.exit(1)
    print("  Download complete.")


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Download and convert ADBench datasets into the project testbed layout.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip downloading .npz files (if already present).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print what would be done without writing any files.",
    )
    parser.add_argument(
        "--cap-n", type=int, default=10000,
        help="Max samples per Classical dataset (default: 10000, per ADBench protocol).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for stratified subsampling (default: 42).",
    )
    args = parser.parse_args()

    # --- 1. Validate dependencies ---
    if not os.path.isfile(POOL_FILE):
        print(f"ERROR: model pool not found: {POOL_FILE}", file=sys.stderr)
        sys.exit(1)

    # --- 2. Download if needed ---
    classical_items = discover_classical(DATASETS_DIR)
    if not classical_items and not args.skip_download:
        if args.dry_run:
            print(f"[dry-run] would download ADBench .npz files to {DATASETS_DIR}/Classical/")
            return
        download_datasets()
        classical_items = discover_classical(DATASETS_DIR)

    print(f"\nDiscovered:")
    print(f"  Classical:    {len(classical_items)} datasets")

    if not classical_items:
        print("\nERROR: No .npz files found. "
              "Please download them or check the path:\n"
              f"  {DATASETS_DIR}", file=sys.stderr)
        sys.exit(1)

    # --- 4. Build testbeds ---
    if classical_items:
        build_testbed(
            "adbench_classical", DATASETS_DIR, classical_items,
            cap_n=args.cap_n, seed=args.seed, dry_run=args.dry_run,
        )

    print("\n" + "="*60)
    print("prepare_adbench.py complete.")
    print("\nNext steps:")
    print("  python score_adbench.py --testbed dataset/adbench_classical --n-jobs 8")
    print("  python calculate_metrics.py --testbed dataset/adbench_classical")


if __name__ == "__main__":
    main()
