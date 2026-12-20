"""
Evaluate AMP-OD with held-out targets.

Each dataset of the testbed is the target once; AMP-OD is fit on the other datasets (all of them for
leave-one-dataset-out, or all but those of the target's group with --group-map) and selects one
detector for the target. The target's labels are used only to score the selected detector.

Examples:
  python run_ampod.py --testbed adbench_classical
  python run_ampod.py --testbed adbench_adv --group-map dataset/adbench_adv/group_map.csv
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from algorithms.ampod import AMPODSelector, load_history  # noqa: E402
from algorithms.ampod.selector import parse_model  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def load_lines(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def load_group_map(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {row["dataset"]: row["group"] for row in csv.DictReader(f)}


def training_datasets(target, datasets, groups):
    """All datasets except the target and, with a group map, the target's group."""
    if groups is None:
        return [d for d in datasets if d != target]
    # A KeyError on an unmapped dataset is intended: a silent fallback would leak the target's group.
    return [d for d in datasets if d != target and groups[d] != groups[target]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--testbed", required=True, help="testbed folder under dataset/, e.g. adbench_classical")
    parser.add_argument("--group-map", default=None,
                        help="CSV with columns dataset,group: leave out the target's whole group (grouped splits)")
    parser.add_argument("--datasets", default=None, help="comma-separated targets (default: all)")
    parser.add_argument("--pool-name", default="standard_pool", help="detector pool folder (default: standard_pool)")
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "results"))
    args = parser.parse_args()

    testbed = args.testbed[len("dataset/"):] if args.testbed.startswith("dataset/") else args.testbed
    root = os.path.join(PROJECT_ROOT, "dataset", testbed)
    datasets = load_lines(os.path.join(root, "datasets.txt"))
    groups = load_group_map(args.group_map) if args.group_map else None
    targets = [d.strip() for d in args.datasets.split(",")] if args.datasets else datasets
    unknown = [d for d in targets if d not in datasets]
    if unknown:
        raise ValueError(f"unknown dataset(s): {unknown}")

    # AP of every detector on every dataset (from calculate_metrics.py), as a long table.
    ap_long, models = load_history(root, args.pool_name)
    ap_of = {ds: dict(zip(rows["model"], rows["ap"])) for ds, rows in ap_long.groupby("dataset", sort=False)}
    auroc_path = os.path.join(root, args.pool_name, "metrics", "roc_auc_full.csv")
    auroc_of = {}
    if os.path.exists(auroc_path):  # AUROC of the selected detector, reported as well
        au = pd.read_csv(auroc_path)
        au.columns = ["dataset"] + [parse_model(c) for c in au.columns[1:]]
        auroc_of = {r["dataset"]: r for _, r in au.iterrows()}

    meta_path = os.path.join(root, "adbench_adv_metadata.csv")
    meta = {}
    if os.path.exists(meta_path):
        m = pd.read_csv(meta_path)
        meta = {r["adbench_adv_name"]: {"outlier_type": r["outlier_type"], "deception": r["deception"]}
                for _, r in m.iterrows()}

    split = "grouped" if groups else "leave-one-dataset-out"
    print(f"AMP-OD on {testbed}: {len(targets)} targets, {len(models)} detectors, {split} splits", flush=True)
    rows = []
    t0 = time.perf_counter()
    for k, target in enumerate(targets, 1):
        train = training_datasets(target, datasets, groups)
        selector = AMPODSelector(testbed_root=root, pool_name=args.pool_name)
        selector.fit(ap_long[ap_long["dataset"].isin(train)], models)
        print(f"[{k}/{len(targets)}] {target} ({len(train)} training datasets)", flush=True)
        chosen = selector.select(target, verbose=True)

        aps = np.array([float(ap_of[target].get(m, 0.0)) for m in models])
        selected_ap = float(ap_of[target][chosen])
        best = int(np.argmax(aps))
        rows.append({
            "dataset": target,
            **meta.get(target, {}),
            "selected_model": str(chosen),
            "gate": selector.last_selection["gate"],
            "route": selector.last_selection["route"],
            "selected_ap": selected_ap,
            "oracle_model": str(models[best]),
            "oracle_ap": float(aps[best]),
            "regret": float(aps[best]) - selected_ap,
            "selected_auroc": float(auroc_of[target][chosen]) if target in auroc_of else float("nan"),
            # Competition rank among all detectors of the pool (1 = best; ties share the best rank).
            "ap_rank": int((aps > selected_ap).sum()) + 1,
        })

    df = pd.DataFrame(rows)
    lines = [
        f"AMP-OD on {testbed} ({split}, {len(df)} targets)",
        f"Mean AP:       {df['selected_ap'].mean():.4f}",
        f"Mean AP rank:  {df['ap_rank'].mean():.2f}  (among {len(models)} detectors)",
        f"Mean AUROC:    {df['selected_auroc'].mean():.4f}",
        f"Mean oracle AP: {df['oracle_ap'].mean():.4f}",
        f"Gate open:     {(df['gate'] == 'open').sum()} of {len(df)}",
    ]
    for col in ("outlier_type", "deception"):
        if col in df.columns:
            lines.append(f"Mean AP by {col}: " + ", ".join(
                f"{v} {g['selected_ap'].mean():.4f}" for v, g in df.groupby(col)))
    lines.append(f"Time: {time.perf_counter() - t0:.1f}s")
    summary = "\n".join(lines)
    print("\n" + summary)

    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "grouped" if groups else "lodo"
    out = os.path.join(args.output_dir, f"ampod_{testbed}_{tag}_{stamp}")
    df.to_csv(out + ".csv", index=False)
    with open(out + "_summary.txt", "w") as f:
        f.write(summary + "\n")
    print(f"Per-dataset results: {out}.csv")


if __name__ == "__main__":
    main()
