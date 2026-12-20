# Third-party notices

This repository is released under the MIT License (see `LICENSE`). It uses the libraries and data below,
which keep their own licenses.

## Libraries and data used, not redistributed

- **PyOD** (https://github.com/yzhao062/pyod): all detectors in the pool (`model_pools/standard_pool.txt`)
  are PyOD implementations; PyOD is installed from PyPI (`requirements.txt`), not included here.
- **ADBench** (https://github.com/Minqi824/ADBench): the ADBench-Classical testbed is built from ADBench's
  `.npz` files, downloaded with ADBench's own utility by `prepare_adbench.py`. No ADBench data is included in
  this repository.
- **ODDS** (https://odds.cs.stonybrook.edu/) and the **DAMI** repository (Campos et al., 2016,
  https://www.dbs.ifi.lmu.de/research/outlier-evaluation/DAMI/): the 15 source datasets of ADBench-Advanced
  come from these repositories, as collected in ELECT's "Wild" testbed. No data is included in this repository.
