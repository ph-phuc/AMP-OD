"""Probe definitions and default settings for AMP-OD.

The same defaults apply to both testbeds. Tuned parameters were selected on ADBench-Classical.
"""

from dataclasses import dataclass
from typing import Tuple

# Detector families. The family id of a candidate is read from its name (see selector.model_family).
FAMILY_NAMES = ("HBOS", "LODA", "IForest", "kNN", "LOF", "OCSVM", "ABOD", "COF")


@dataclass(frozen=True)
class AMPODConfig:
    # Probe pool M_probe (10 detectors, as written in models.txt) and the family of each probe.
    probe_model_names: Tuple[str, ...] = (
        "('HBOS', (10, 0.5))",
        "('LODA', (10, 100))",
        "('IForest', (100, 0.5))",
        "('kNN', ('largest', 5))",
        "('kNN', ('mean', 10))",
        "('LOF', ('euclidean', 10))",
        "('LOF', ('manhattan', 20))",
        "('OCSVM', ('rbf', 0.5))",
        "('ABOD', 5)",
        "('COF', 5)",
    )
    probe_families: Tuple[int, ...] = (0, 1, 2, 3, 3, 4, 4, 5, 6, 7)
    # Anchors M_base (positions in probe_model_names): their scores enter the descriptor z.
    anchor_positions: Tuple[int, ...] = (0, 1, 2)
    # The first four probes are the canonical probes G of LOO-FPP (HBOS, LODA, IForest, kNN).
    num_canonical_probes: int = 4
    num_families: int = 8

    # ---- Tuned ----
    pseudo_label_percentile: float = 95.0  # LOO-FPP pseudo-labels: points above the 0.95 quantile
    gate_min_range: float = 0.40          # delta_range: spread of the canonical LOO-AP values
    gate_quality: float = 0.80            # delta_quality: LOO-AP of the leading family
    gate_margin: float = 0.15             # delta_margin: lead over the second family
    family_temperature: float = 0.10      # tau: temperature of the family evidence P(F | probes)
    guard_ratio: float = 0.975            # delta_guard: family guard
    gamma: float = 0.40                   # weight of target evidence
    num_candidates: int = 20              # K: candidates by LCB
    lcb_delta: float = 0.05               # delta: LCB penalty scale

    # ---- Fixed ----
    near_miss_ratio: float = 0.90         # delta_band: lower end of the near-miss band
    similarity_temperature: float = 0.5   # temperature of the similarity weights w_i(D)
    family_first_blend: float = 0.5       # family-first route: 1/2 H+ + 1/2 mean AP
