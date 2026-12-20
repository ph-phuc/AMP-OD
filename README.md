# AMP-OD: Active Model Probing for Unsupervised Outlier Model Selection

**KDD 2027** · [Citation](#citation)

Hong-Phuc Phan\*, Tuan-Anh Vu\*, Tung Kieu\*, Son Ha Xuan, Sean Bin Yang, Bin Yang, Christian S. Jensen (\*equal contribution)

AMP-OD selects one of 297 outlier detectors for an unlabeled dataset. It runs 10 inexpensive probes and combines their scores with historical detector performance.

![How AMP-OD selects a detector](docs/figures/overview.png)

## Installation

Use Python 3.10. A CPU is sufficient.

```bash
git clone https://github.com/ph-phuc/AMP-OD.git
cd AMP-OD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Try AMP-OD

Run `python demo.py` after installation. The demo builds three small synthetic history datasets, runs 10 probes on a new unlabeled target, and selects from 11 candidates. It prints the chosen detector and the five highest-scoring rows. All demo data are generated locally.

## Reproduce the results

| Testbed | Evaluation | Mean AP | Mean rank | AUROC |
|---|---|---:|---:|---:|
| ADBench-Classical | 47 held-out datasets | 0.4106 | 83.55 | 0.7799 |
| ADBench-Advanced | 15 held-out groups, 90 variants | 0.4897 | 67.51 | 0.8855 |

### ADBench-Classical

The first run scores all 297 detectors on each dataset. Subsequent evaluations reuse those scores.

```bash
git clone https://github.com/Minqi824/ADBench external_reference/ADBench
python prepare_adbench.py
python score_adbench.py --testbed dataset/adbench_classical --n-jobs 8
python calculate_metrics.py --testbed dataset/adbench_classical
python run_ampod.py --testbed adbench_classical
```

In the ADBench-Classical timing benchmark, the 10 probes took a median of **1.9 seconds** on one CPU core after warm-up. This timing capped ABOD and COF at 2,000 rows. Accuracy evaluations used all rows of each test dataset.

### ADBench-Advanced

Place the 15 base datasets from [ELECT](https://github.com/yzhao062/ELECT) in `dataset/wild/data/` as headerless `{Name}_X.csv` and `{Name}_y.csv` files (1 for outliers, 0 for inliers). See [dataset names and checksum](docs/DATASETS.md).

```bash
python generate_adbench_adv.py --seed 42 --n-jobs 12
python calculate_metrics.py --testbed dataset/adbench_adv
python run_ampod.py --testbed adbench_adv --group-map dataset/adbench_adv/group_map.csv
```

The group map holds out all six variants of each base dataset together. Both evaluations write per-dataset results and a summary to `results/`.

<details>
<summary>Use AMP-OD on your own data</summary>

Build ADBench-Classical first to obtain the historical scores. Use a headerless CSV with one row per sample and numeric features only.

```python
import numpy as np
import pandas as pd
from algorithms.ampod import AMPODSelector, load_history
from utils.scoring import score_one_model

X = pd.read_csv("my_data.csv", header=None)        # unlabeled, numeric features only
X32 = X.to_numpy(dtype=np.float32)

ap, models = load_history("dataset/adbench_classical")
selector = AMPODSelector("dataset/adbench_classical").fit(ap, models)

probes = np.column_stack([score_one_model(m, X32) for m in selector.config.probe_model_names])
detector = selector.select_from_probes(probes, X)  # e.g. ('kNN', ('mean', 10))
scores = score_one_model(str(detector), X32)        # outlier scores of the selected detector
print(detector, selector.last_selection)
```

</details>

## Citation

If you use AMP-OD in your research, please cite:

```bibtex
@inproceedings{ampod2027,
  title     = {{AMP-OD}: Active Model Probing for Unsupervised Outlier Model Selection},
  author    = {Hong-Phuc Phan and Tuan-Anh Vu and Tung Kieu and Son Ha Xuan and Sean Bin Yang and Bin Yang and Christian S. Jensen},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)},
  year      = {2027},
  doi       = {10.1145/3862868.3871139},
}
```

[MIT License](LICENSE) · [Data and library credits](THIRD_PARTY_NOTICES.md)
