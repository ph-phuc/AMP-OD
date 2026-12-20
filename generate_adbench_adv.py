"""
Generate the ADBench-Advanced testbed (90 datasets):

    15 base datasets  x  3 outlier settings  x  2 deceptions

A controlled stress test: synthetic variants whose static descriptors are distorted, so that
they say little about which detector family works best.

Construction
------------
1. Base datasets (``MOTHERSETS``, the "Wild" testbed of ELECT, collected from the ODDS and DAMI
   repositories): keep the inliers, drop constant columns, standardize.

2. Outlier injection (``OUTLIER_TYPES``; n_out = max(10, 5% of the inliers)):
   - dependency:            sample each feature independently from inliers and select candidates
                            by Mahalanobis distance.
   - dependency_strong:     the same generator with a different seed: an independent second draw.
   - tight_extreme_cluster: one very tight cluster, 14-18 inlier standard deviations from an
                            inlier k-means centroid along a random direction.

3. Deceptions (``DECEPTION_TYPES``):
   - noise:   append 15 Gaussian columns, scaled by the inlier std before injection.
   - permute: random column permutation.

Output (under dataset/<output-name>/, default dataset/adbench_adv/)
------
  datasets.txt                        names of the 90 datasets
  adbench_adv_metadata.csv            base dataset, outlier setting and deception of each dataset
  group_map.csv                       dataset,group (group = base dataset), for run_ampod.py --group-map
  data/ADBenchAdv_<name>_X.csv        features (no header)
  data/ADBenchAdv_<name>_y.csv        labels 0/1 (no header)
  <pool>/models.txt                   copy of the pool file (not with --dry-run)
  <pool>/scores/ADBenchAdv_<name>.csv scores of every detector of the pool (not with --dry-run)

Input: dataset/wild/data/{Name}_X.csv and {Name}_y.csv for the 15 base datasets.

Usage
-----
    python generate_adbench_adv.py --seed 42 --n-jobs 12     # data and pool scores
    python generate_adbench_adv.py --seed 42 --dry-run       # data only
"""

import argparse
import hashlib
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from utils.labels import binary_labels
from utils.scoring import run_all_models

def deterministic_hash(obj):
    """Integer hash that is stable across runs (Python's hash() of a str is salted per process)."""
    s = str(obj).encode('utf-8')
    return int(hashlib.md5(s).hexdigest(), 16)


# ---------------------------------------------------------------------------
#  Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "dataset", "wild", "data")  # the 15 base datasets

# ---------------------------------------------------------------------------
#  15 Mothersets
# ---------------------------------------------------------------------------

MOTHERSETS = [
    "Waveform",
    "Annthyroid",
    "PenDigits",
    "PageBlocks",
    "Cardiotocography",
    "Wilt",
    "SpamBase",
    "WDBC",
    "Pima",
    "Shuttle",
    "Stamps",
    "WBC",
    "Glass",
    "WPBC",
    "HeartDisease",
]

OUTLIER_TYPES = ["dependency", "dependency_strong", "tight_extreme_cluster"]
DECEPTION_TYPES = ["noise", "permute"]

# ---------------------------------------------------------------------------
#  Step 1: Motherset extraction (inliers only)
# ---------------------------------------------------------------------------


def load_dataset(name: str):
    """Return (X, y) for a benchmark dataset from data/."""
    x_path = os.path.join(DATA_DIR, f"{name}_X.csv")
    y_path = os.path.join(DATA_DIR, f"{name}_y.csv")
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        raise FileNotFoundError(f"Missing data files for {name}")
    # Detect header: try to parse the first cell as float; use header=None if it succeeds
    with open(x_path) as _f:
        _first = _f.readline().strip().split(",")[0]
    try:
        float(_first)
        has_header = False
    except ValueError:
        has_header = True
    X = pd.read_csv(x_path, header=0 if has_header else None).to_numpy(dtype=np.float64)
    labels = pd.read_csv(y_path, header=None, skip_blank_lines=False)
    if labels.shape != (len(X), 1):
        raise ValueError(f"{name}: expected one label per feature row")
    y = binary_labels(labels.iloc[:, 0])
    return X, y


def extract_inliers(name: str) -> np.ndarray:
    """Return only the inlier rows (y == 0) from a benchmark dataset."""
    X, y = load_dataset(name)
    mask = y == 0
    X_clean = X[mask]
    # Sanitise: remove constant columns, then NaN/Inf
    X_clean = np.nan_to_num(X_clean, nan=0.0, posinf=1e6, neginf=-1e6)
    col_std = X_clean.std(axis=0)
    keep = col_std > 1e-10
    if not keep.all():
        X_clean = X_clean[:, keep]
    # Normalise to zero-mean / unit-variance so that outlier injection,
    # direction vectors, and noise scales all operate in a common space.
    X_clean = StandardScaler().fit_transform(X_clean)
    return X_clean


# ---------------------------------------------------------------------------
#  Step 2: Outlier injection
# ---------------------------------------------------------------------------


def inject_tight_extreme_cluster_outliers(X: np.ndarray, n_out: int, seed: int):
    """
    One very tight cluster of outliers at an extreme position.

    Construction:
        All n_out outliers are drawn around a single centre placed at
        anchor + m * sigma * u, where anchor is an inlier k-means centroid,
        sigma the per-feature inlier std, u a random unit direction and
        m ~ Uniform(14, 18); the spread around the centre is 0.001 * sigma.
    """
    rng = np.random.RandomState(seed)
    n, d = X.shape
    sigma = X.std(axis=0) + 1e-8

    # Find inlier centroids (to place clusters far from them)
    k = min(3, n // 10)
    k = max(1, k)
    km = KMeans(n_clusters=k, random_state=seed, n_init=5)
    km.fit(X)

    anchor = km.cluster_centers_[0]
    direction = rng.randn(d)
    direction /= np.linalg.norm(direction) + 1e-12
    magnitude = rng.uniform(14.0, 18.0)
    center = anchor + magnitude * sigma * direction

    # cluster spread = 0.001 x inlier std, so all points are essentially at the same location
    tight_sigma = 0.001 * sigma
    outliers = rng.normal(center, tight_sigma, size=(n_out, d))

    X_new = np.vstack([X, outliers])
    y_new = np.concatenate([np.zeros(n, dtype=int), np.ones(n_out, dtype=int)])
    return X_new, y_new


def inject_dependency_outliers(X: np.ndarray, n_out: int, seed: int):
    """Sample each feature independently from a random inlier. Keep candidates whose
    Mahalanobis distance exceeds the inlier 99th percentile. If too few qualify,
    use the farthest candidates sampled within the attempt budget.
    """
    rng = np.random.RandomState(seed)
    n, d = X.shape
    mu = X.mean(axis=0)

    # Empirical covariance and its inverse (for Mahalanobis filtering)
    cov = np.cov(X, rowvar=False)
    cov += np.eye(d) * 1e-6
    try:
        cov_inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(cov)

    # Mahalanobis threshold: 99th percentile of the inlier distances.
    diffs = X - mu
    inlier_mahal = np.sqrt(np.sum(diffs @ cov_inv * diffs, axis=1))
    mahal_threshold = np.percentile(inlier_mahal, 99)

    # Generate candidates: independently sample each feature from a random inlier
    outliers = []
    all_candidates = []  # (mahalanobis, point) for fallback sorting
    max_attempts = n_out * 200
    for _ in range(max_attempts):
        pt = np.array([X[rng.randint(n), j] for j in range(d)])
        diff = pt - mu
        mahal = np.sqrt(diff @ cov_inv @ diff)
        all_candidates.append((mahal, pt))
        if mahal > mahal_threshold:
            outliers.append(pt)
            if len(outliers) >= n_out:
                break

    # Fallback: take the highest-Mahalanobis candidates
    if len(outliers) < n_out:
        all_candidates.sort(key=lambda x: -x[0])
        outliers = [p for _, p in all_candidates[:n_out]]

    outliers = np.array(outliers[:n_out], dtype=np.float64)
    X_new = np.vstack([X, outliers])
    y_new = np.concatenate([np.zeros(n, dtype=int),
                            np.ones(n_out, dtype=int)])
    return X_new, y_new


# ---------------------------------------------------------------------------
#  Step 3: Static-feature deception transforms
# ---------------------------------------------------------------------------


def apply_noise_padding(X: np.ndarray, seed: int, inlier_std: np.ndarray, n_noise: int = 15) -> np.ndarray:
    """
    Append n_noise irrelevant Gaussian columns. The noise scale is the mean per-column std of the
    inliers before injection, so the injected outliers do not inflate it.
    """
    rng = np.random.RandomState(seed)
    noise_scale = float(inlier_std.mean()) + 1e-8
    noise = rng.normal(0, noise_scale, size=(X.shape[0], n_noise))
    return np.hstack([X, noise])


def apply_permutation(X: np.ndarray, seed: int) -> np.ndarray:
    """
    Apply X_new = X[:, π]  (random column permutation).

    A column permutation renames the features: every detector receives the
    same values in a different column order.  Detectors that are invariant to
    feature order (e.g. kNN, LOF, OCSVM, HBOS) give identical scores; randomised
    detectors such as IForest and LODA can give slightly different scores
    because their random draws meet the features in a different order.

    Order-dependent static descriptors (per-feature statistic profiles, the
    feature correlation matrix layout, PCA loading order) change, while the
    data's geometry does not.  A permutation is used instead of a rotation
    because HBOS, IForest and LODA are not rotation-invariant, so a rotation
    would also change which detector is best.
    """
    rng = np.random.RandomState(seed)
    perm = rng.permutation(X.shape[1])
    return X[:, perm].astype(np.float64)


# ---------------------------------------------------------------------------
#  Step 4: Save files
# ---------------------------------------------------------------------------


def _load_models(model_pool_file) -> list:
    """Load the model pool (one tuple literal per line)."""
    with open(model_pool_file) as f:
        return [l.strip() for l in f if l.strip()]


def save_dataset(name: str, X: np.ndarray, y: np.ndarray,
                 scores: np.ndarray, data_dir: str, scores_dir: str):
    """Write X.csv, y.csv, and scores CSV for one ADBench-Advanced dataset."""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(scores_dir, exist_ok=True)

    # Feature matrix (no header, float)
    np.savetxt(os.path.join(data_dir, f"{name}_X.csv"),
               X, delimiter=",", fmt="%.8f")

    # Labels (no header, 0/1)
    np.savetxt(os.path.join(data_dir, f"{name}_y.csv"),
               y.reshape(-1, 1), delimiter=",", fmt="%d")

    # Score matrix (no header, float)
    np.savetxt(os.path.join(scores_dir, f"{name}.csv"),
               scores, delimiter=",", fmt="%.8f")


# ---------------------------------------------------------------------------
#  Main orchestrator
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Generate the ADBench-Advanced testbed")
    p.add_argument("--n-jobs", type=int, default=4,
                   help="Parallel workers for model scoring (default: 4)")
    p.add_argument("--seed", type=int, default=42,
                   help="Master RNG seed (default: 42)")
    p.add_argument("--dry-run", action="store_true",
                   help="Generate X/y files only; skip model scoring")
    p.add_argument("--mothersets", nargs="+", default=None,
                   help="Subset of mothersets to process (default: all 15)")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip score generation if scores CSV already exists")
    p.add_argument("--output-name", type=str, default="adbench_adv",
                   help="Output directory name under dataset/ (default: adbench_adv)")
    p.add_argument("--model-pool", type=str, default="model_pools/standard_pool.txt",
                   help="Path to model pool file (default: model_pools/standard_pool.txt)")
    return p.parse_args()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()
    master_seed = args.seed
    n_jobs = args.n_jobs
    dry_run = args.dry_run
    mothersets = args.mothersets or MOTHERSETS
    output_name = args.output_name
    model_pool_file = args.model_pool

    if not dry_run and not os.path.exists(model_pool_file):
        sys.exit(f"ERROR: model pool file not found: {model_pool_file}")

    # Output paths: dataset/<output-name>/data and dataset/<output-name>/<pool>/scores, where
    # <pool> is the pool file name without extension (e.g. standard_pool).
    pool_basename = os.path.splitext(os.path.basename(model_pool_file))[0]
    out_root = os.path.join(SCRIPT_DIR, "dataset", output_name)
    out_data_dir = os.path.join(out_root, "data")
    pool_dir = os.path.join(out_root, pool_basename)
    out_scores_dir = os.path.join(pool_dir, "scores")
    os.makedirs(out_data_dir, exist_ok=True)
    if not dry_run:
        os.makedirs(out_scores_dir, exist_ok=True)

    # Load models only when needed (non-dry-run)
    if not dry_run:
        models = _load_models(model_pool_file)
        print(f"Loaded {len(models)} models from {model_pool_file}")
    else:
        models = []
    print(f"Mothersets  : {len(mothersets)}")
    print(f"Outlier types: {OUTLIER_TYPES}")
    print(f"Deceptions  : {DECEPTION_TYPES}")
    expected = len(mothersets) * len(OUTLIER_TYPES) * len(DECEPTION_TYPES)
    print(f"Expected datasets: {expected}")
    if dry_run:
        print("[DRY RUN] Skipping model scoring.\n")

    all_names = []
    dataset_meta = []   # (name, motherset, outlier_type, deception)

    t0_global = time.time()

    for ms_name in mothersets:
        print(f"\n{'='*70}")
        print(f"Motherset: {ms_name}")
        print(f"{'='*70}")

        try:
            X_clean = extract_inliers(ms_name)
        except ValueError as exc:
            sys.exit(f"{ms_name}: {exc}")
        except FileNotFoundError as e:
            sys.exit(f"Missing motherset {ms_name}: {e}\n"
                     f"Place {ms_name}_X.csv and {ms_name}_y.csv under {DATA_DIR} (see README).")

        n_in = len(X_clean)
        n_out = max(10, int(0.05 * n_in))
        print(f"  Inliers: {n_in:,}  Features: {X_clean.shape[1]}  Outliers to inject: {n_out}")

        for ot in OUTLIER_TYPES:
            # Derive a deterministic seed per (motherset, outlier_type)
            ot_seed = master_seed + deterministic_hash((ms_name, ot)) % (2**20)

            if ot == "tight_extreme_cluster":
                X_inj, y_inj = inject_tight_extreme_cluster_outliers(X_clean, n_out, ot_seed)
            elif ot == "dependency_strong":
                # The same dependency generator (same 99th-percentile Mahalanobis
                # filter) with a different seed (ot_seed + 42): an independent
                # second draw of dependency outliers.
                X_inj, y_inj = inject_dependency_outliers(X_clean, n_out, ot_seed + 42)
            elif ot == "dependency":
                X_inj, y_inj = inject_dependency_outliers(X_clean, n_out, ot_seed)
            else:
                raise ValueError(f"Unknown outlier type: {ot}")

            for dec in DECEPTION_TYPES:
                dec_seed = master_seed + deterministic_hash((ms_name, ot, dec)) % (2**20)
                name = f"ADBenchAdv_{ms_name}_{ot}_{dec}"

                if dec == "noise":
                    # Pass the inlier std (before injection) so noise scale is
                    # not inflated by the injected outlier points.
                    X_final = apply_noise_padding(X_inj, dec_seed,
                                                  inlier_std=X_clean.std(axis=0))
                else:
                    X_final = apply_permutation(X_inj, dec_seed)

                all_names.append(name)
                dataset_meta.append((name, ms_name, ot, dec))

                scores_csv = os.path.join(out_scores_dir, f"{name}.csv")
                if args.skip_existing and os.path.exists(scores_csv):
                    print(f"  [skip-existing] {name}")
                    # Scores exist: write X/y only if they are missing.
                    x_csv = os.path.join(out_data_dir, f"{name}_X.csv")
                    y_csv = os.path.join(out_data_dir, f"{name}_y.csv")
                    if not os.path.exists(x_csv):
                        np.savetxt(x_csv, X_final, delimiter=",", fmt="%.8f")
                    if not os.path.exists(y_csv):
                        np.savetxt(y_csv, y_inj.reshape(-1, 1), delimiter=",", fmt="%d")
                    continue

                print(f"\n  [{name}]")
                print(f"    X shape: {X_final.shape}  outliers: {y_inj.sum()}")

                if dry_run:
                    # Save X/y but not scores
                    np.savetxt(os.path.join(out_data_dir, f"{name}_X.csv"),
                               X_final, delimiter=",", fmt="%.8f")
                    np.savetxt(os.path.join(out_data_dir, f"{name}_y.csv"),
                               y_inj.reshape(-1, 1), delimiter=",", fmt="%d")
                    print(f"    [dry-run] X/y saved, skipping scoring")
                    continue

                t0 = time.time()
                try:
                    scores = run_all_models(X_final, models, n_jobs=n_jobs)
                except ValueError as exc:
                    sys.exit(f"{name}: {exc}")
                elapsed = time.time() - t0
                print(f"    Scores: {scores.shape}  ({elapsed:.1f}s, {n_jobs} workers)")

                save_dataset(name, X_final, y_inj, scores, out_data_dir, out_scores_dir)
                print(f"    Saved -> {name}")

    # -----------------------------------------------------------------------
    #  Write metadata files
    # -----------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("Writing metadata files ...")

    # datasets.txt (at root level)
    datasets_txt = os.path.join(out_root, "datasets.txt")
    with open(datasets_txt, "w") as f:
        f.write("\n".join(all_names) + "\n")
    print(f"  datasets.txt  -> {len(all_names)} datasets")

    # adbench_adv_metadata.csv (at root level)
    meta_df = pd.DataFrame(dataset_meta,
                           columns=["adbench_adv_name", "motherset", "outlier_type", "deception"])
    meta_csv = os.path.join(out_root, "adbench_adv_metadata.csv")
    meta_df.to_csv(meta_csv, index=False)
    print(f"  adbench_adv_metadata.csv -> {meta_csv}")

    # group_map.csv for the grouped splits of run_ampod.py: the group of a dataset is its base dataset.
    group_csv = os.path.join(out_root, "group_map.csv")
    meta_df.rename(columns={"adbench_adv_name": "dataset", "motherset": "group"})[["dataset", "group"]] \
        .to_csv(group_csv, index=False)
    print(f"  group_map.csv -> {group_csv}")

    # models.txt (not with --dry-run)
    if not dry_run:
        models_txt_dst = os.path.join(pool_dir, "models.txt")
        shutil.copy2(model_pool_file, models_txt_dst)
        print(f"  models.txt    -> copied to {pool_basename}/")

    elapsed_total = time.time() - t0_global
    print(f"\nTotal time: {elapsed_total:.1f}s")
    if dry_run:
        print(f"ADBench-Advanced testbed ready at: {out_root} (dry-run: no scoring)")
    else:
        print(f"ADBench-Advanced testbed ready at: {out_root}")


if __name__ == "__main__":
    main()
