"""Select an outlier detector using target probe scores and historical average precision.

Fit on labeled history datasets, then call ``select_from_probes`` with an unlabeled
target's probe scores and features. For a held-out dataset with scores already on
disk, ``select`` loads the inputs from the testbed.
"""

import ast
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import AMPODConfig
from .features import descriptor

DISTANCE_FAMILIES = frozenset({3, 4, 7})  # kNN, LOF, COF


def parse_model(text: str):
    """models.txt and ap_full.csv store detectors as tuple literals, e.g. ('kNN', ('mean', 10))."""
    text = text.strip()
    if text.startswith("("):
        try:
            return ast.literal_eval(text)
        except (SyntaxError, ValueError):
            pass
    return text


def load_history(testbed_root: str, pool_name: str = "standard_pool") -> Tuple[pd.DataFrame, List]:
    """AP of every detector of the pool on every dataset of a testbed, as a long table
    (dataset, model, ap), and the detectors in models.txt order."""
    with open(os.path.join(testbed_root, pool_name, "models.txt")) as f:
        models = [parse_model(line) for line in f if line.strip()]
    ap = pd.read_csv(os.path.join(testbed_root, pool_name, "metrics", "ap_full.csv"))
    ap.columns = ["dataset"] + [parse_model(c) for c in ap.columns[1:]]
    return ap.melt(id_vars="dataset", var_name="model", value_name="ap"), models


def model_family(model) -> int:
    """Family id of a detector (see config.FAMILY_NAMES); -1 if unknown."""
    name = model[0] if isinstance(model, (list, tuple)) else str(model)
    if "IForest" in name: return 2
    if "kNN"     in name: return 3
    if "LOF"     in name: return 4
    if "OCSVM"   in name: return 5
    if "ABOD"    in name: return 6
    if "COF"     in name: return 7
    if "HBOS"    in name: return 0
    if "LODA"    in name: return 1
    return -1


def _minmax(v: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi - lo > 1e-9:
        return (v - lo) / (hi - lo)
    return np.zeros_like(v, dtype=np.float64)


CacheKey = Tuple[str, str, str, AMPODConfig, Tuple[int, ...]]


class AMPODSelector:
    """AMP-OD for one held-out target: ``fit`` on the training datasets, then ``select``."""

    # Per-dataset caches shared by all folds: neither depends on the training datasets.
    _descriptor_cache: Dict[CacheKey, np.ndarray] = {}
    _evidence_cache: Dict[CacheKey, Tuple[int, Optional[np.ndarray]]] = {}

    def __init__(self, testbed_root: str, pool_name: str = "standard_pool",
                 config: Optional[AMPODConfig] = None):
        self.config = config or AMPODConfig()
        self.testbed_root = testbed_root
        self.pool_name = pool_name
        self.scores_dir = os.path.join(testbed_root, pool_name, "scores")
        self.data_dir = os.path.join(testbed_root, "data")
        self.last_selection: Dict[str, object] = {}

    # ------------------------------------------------------------------
    #  Data access
    # ------------------------------------------------------------------

    def _load_scores(self, dataset_name: str) -> Optional[np.ndarray]:
        """Score matrix (n_points, n_models) of a dataset, columns in models.txt order."""
        path = os.path.join(self.scores_dir, f"{dataset_name}.csv")
        if not os.path.exists(path):
            return None
        return pd.read_csv(path, header=None, float_precision="round_trip").to_numpy()

    def _load_features(self, dataset_name: str) -> Optional[pd.DataFrame]:
        """Raw feature table X of a dataset (no header), or None if missing."""
        path = os.path.join(self.data_dir, f"{dataset_name}_X.csv")
        if not os.path.exists(path):
            return None
        return pd.read_csv(path, header=None)

    def _resolve_probes(self, models: List) -> None:
        self.probe_cols: List[int] = []
        for name in self.config.probe_model_names:
            key = ast.literal_eval(name) if name.startswith("(") else name
            if key not in models:
                raise ValueError(f"probe {name} is not in the detector pool")
            self.probe_cols.append(models.index(key))

    # ------------------------------------------------------------------
    #  Step 1: descriptor z (25 dims)
    # ------------------------------------------------------------------

    def _probe_scores(self, dataset_name: str) -> Optional[np.ndarray]:
        """Scores of the 10 probes (n_points, 10), in probe_model_names order."""
        score_mat = self._load_scores(dataset_name)
        return None if score_mat is None else score_mat[:, self.probe_cols]

    def _cache_key(self, dataset_name: str) -> CacheKey:
        return (os.path.realpath(self.testbed_root), self.pool_name, dataset_name,
                self.config, tuple(self.probe_cols))

    def _descriptor(self, dataset_name: str) -> Optional[np.ndarray]:
        key = self._cache_key(dataset_name)
        if key in AMPODSelector._descriptor_cache:
            return AMPODSelector._descriptor_cache[key]
        probes = self._probe_scores(dataset_name)
        if probes is None:
            return None
        z = descriptor(probes, self._load_features(dataset_name), list(self.config.anchor_positions))
        AMPODSelector._descriptor_cache[key] = z
        return z

    # ------------------------------------------------------------------
    #  Steps 2-3: LOO-FPP and the evidence gate
    # ------------------------------------------------------------------

    def _loo_ap(self, scores: List[np.ndarray], held_out: int) -> float:
        others = [scores[j] for j in range(len(scores)) if j != held_out]
        consensus = sum(others) / len(others)
        threshold = np.percentile(consensus, float(self.config.pseudo_label_percentile))
        pseudo = (consensus >= threshold).astype(np.int32)
        if pseudo.sum() < 2:
            return 0.0
        return float(average_precision_score(pseudo, scores[held_out]))

    def _family_evidence(self, probes: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        """From the probe scores (n_points, 10): (leading canonical family, P(F | probes) over the
        8 families), or (-1, None) when the gate is closed."""
        cfg = self.config
        # LOO-AP of the four canonical probes, each held out from the consensus of the others.
        canonical = [_minmax(probes[:, i].astype(np.float64))
                     for i in range(cfg.num_canonical_probes)]
        loo = np.array([self._loo_ap(canonical, i) for i in range(len(canonical))],
                       dtype=np.float64)
        ranked = np.sort(loo)[::-1]
        spread = float(loo.max() - loo.min())
        margin = float(ranked[0] - ranked[1])
        lead = float(ranked[0])
        gate_open = spread >= cfg.gate_min_range or (
            margin >= cfg.gate_margin and lead >= cfg.gate_quality)
        if not gate_open:
            return -1, None

        # Second pass over the eight families (family score = mean of its probes), used to
        # share the kNN evidence among the distance family.
        probe_scores = [_minmax(probes[:, p].astype(np.float64)) for p in range(probes.shape[1])]
        members: Dict[int, List[int]] = {}
        for p, fam in enumerate(cfg.probe_families):
            members.setdefault(fam, []).append(p)
        families = sorted(members)
        fam_scores = [np.mean([probe_scores[p] for p in members[f]], axis=0) for f in families]
        loo_fam = np.zeros(cfg.num_families, dtype=np.float64)
        for k, f in enumerate(families):
            loo_fam[f] = self._loo_ap(fam_scores, k)

        # P(F | probes): softmax over the canonical families, kNN mass shared by LOO-AP.
        logits = loo / max(float(cfg.family_temperature), 1e-3)
        logits -= logits.max()
        p4 = np.exp(logits)
        p4 /= p4.sum()
        evidence = np.zeros(cfg.num_families, dtype=np.float64)
        evidence[:len(p4)] = p4
        dist = np.array([loo_fam[f] for f in (3, 4, 7)], dtype=np.float64)
        if dist.sum() > 1e-9 and p4[3] > 1e-6:
            shares = dist / dist.sum()
            evidence[3], evidence[4], evidence[7] = p4[3] * shares[0], p4[3] * shares[1], p4[3] * shares[2]
        return int(np.argmax(loo)), evidence

    # ------------------------------------------------------------------
    #  fit: statistics of the training datasets
    # ------------------------------------------------------------------

    def fit(self, train_ap: pd.DataFrame, models: List) -> "AMPODSelector":
        """``train_ap``: long table (dataset, model, ap) of the training datasets only."""
        self.models = list(models)
        self._resolve_probes(self.models)
        self.families = np.array([model_family(m) for m in self.models], dtype=np.int32)

        descriptors, ap_rows = [], []
        for ds in sorted(train_ap["dataset"].unique().tolist()):
            z = self._descriptor(ds)
            if z is None:
                continue
            rows = train_ap[train_ap["dataset"] == ds]
            ap_map = dict(zip(rows["model"], rows["ap"]))
            descriptors.append(z)
            ap_rows.append(np.array([ap_map.get(m, 0.0) for m in self.models], dtype=np.float32))
        if not ap_rows:
            raise ValueError("no training dataset has a score file")

        Z = np.stack(descriptors)
        A = np.stack(ap_rows)                       # (N_train, N_models) AP matrix
        self.n_train = int(A.shape[0])

        # Mean AP and the spread of min-max-normalized AP, for the LCB.
        lo = A.min(axis=1, keepdims=True)
        span = A.max(axis=1, keepdims=True) - lo
        rho = np.zeros_like(A, dtype=np.float32)
        ok = span[:, 0] > 1e-9
        rho[ok] = (A[ok] - lo[ok]) / span[ok]
        self.mean_ap = A.mean(axis=0)
        self.std_rho = rho.std(axis=0, ddof=0)
        self.train_ap = A.astype(np.float32)

        # Standardized descriptors, unit length, for the similarity weights.
        self.z_mean = Z.mean(axis=0)
        self.z_std = Z.std(axis=0) + 1e-8
        Z = (Z - self.z_mean) / self.z_std
        self.z_train_unit = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
        return self

    # ------------------------------------------------------------------
    #  select: commit
    # ------------------------------------------------------------------

    def select(self, dataset_name: str, verbose: bool = False):
        """Select a detector for a dataset of the testbed (its score file must exist)."""
        z = self._descriptor(dataset_name)
        if z is None:
            raise ValueError(f"no score file for {dataset_name}")
        key = self._cache_key(dataset_name)
        if key not in AMPODSelector._evidence_cache:
            AMPODSelector._evidence_cache[key] = self._family_evidence(self._probe_scores(dataset_name))
        lead_family, evidence = AMPODSelector._evidence_cache[key]
        return self._commit(z, lead_family, evidence, verbose)

    def select_from_probes(self, probe_scores: np.ndarray, X=None, verbose: bool = False):
        """Select a detector for a new dataset from the scores of the 10 probes.

        probe_scores: (n_points, 10), columns in config.probe_model_names order, computed as
        utils.scoring.score_one_model does (it standardizes X and fixes the seed).
        X: the raw feature table (n_points, d), for dims 21-25 of z (zeros if None).
        """
        probes = np.asarray(probe_scores, dtype=np.float64)
        X_raw = None if X is None else pd.DataFrame(np.asarray(X))
        z = descriptor(probes, X_raw, list(self.config.anchor_positions))
        lead_family, evidence = self._family_evidence(probes)
        return self._commit(z, lead_family, evidence, verbose)

    def _commit(self, z: np.ndarray, lead_family: int, evidence: Optional[np.ndarray], verbose: bool):
        cfg = self.config
        z = (z - self.z_mean) / self.z_std

        # H: similarity-weighted AP of each detector over the training datasets.
        sims = self.z_train_unit @ (z / (np.linalg.norm(z) + 1e-8)).astype(np.float32)
        w = np.exp((sims - sims.max()) / max(float(cfg.similarity_temperature), 1e-6))
        w /= w.sum() + 1e-12
        H = w @ self.train_ap

        # LCB(m) = mean AP - c * std, c = sqrt(2 log(3 |M| / delta) / N_train).
        n_models = len(self.models)
        delta = float(np.clip(float(cfg.lcb_delta), 1e-6, 0.5))
        coef = float(np.sqrt((2.0 * np.log((3.0 * max(n_models, 2)) / delta)) / float(max(self.n_train, 1))))
        lcb = self.mean_ap.astype(np.float64) - coef * self.std_rho.astype(np.float64)

        # Candidates: top K by LCB plus the best detector (by mean AP) of each family.
        top = np.argsort(-lcb, kind="stable")[:min(int(cfg.num_candidates), n_models)].astype(np.int64)
        best_of_family: Dict[int, int] = {}
        for i in range(n_models):
            f = int(self.families[i])
            if f < 0:
                continue
            if f not in best_of_family or float(self.mean_ap[i]) > float(self.mean_ap[best_of_family[f]]):
                best_of_family[f] = i
        top = np.unique(np.concatenate([top, np.array(list(best_of_family.values()), dtype=np.int64)]))
        cand = [(int(i), float(self.mean_ap[i]) - coef * float(self.std_rho[i])) for i in top]
        cand.sort(key=lambda c: c[1], reverse=True)

        route, use_evidence = "history rule", False
        choice = None
        if evidence is not None:
            # Family guard: the leading family (distance family if kNN leads) must be competitive.
            targets = DISTANCE_FAMILIES if lead_family in DISTANCE_FAMILIES else frozenset({lead_family})
            in_target = [i for i in range(n_models) if int(self.families[i]) in targets]
            best_target = max((float(self.mean_ap[i]) for i in in_target), default=0.0)
            best_all = max((float(self.mean_ap[i]) for i in range(n_models)), default=0.0)
            if best_all > 1e-9 and best_target >= best_all * cfg.guard_ratio:
                # Family-first: best detector of the family by 1/2 H+ + 1/2 mean AP, where H+
                # weights the training datasets by their (non-negative) cosine similarity.
                z32 = z.astype(np.float32)
                s = np.clip(self.z_train_unit @ (z32 / (np.linalg.norm(z32) + 1e-8)), 0.0, None)
                w_plus = s / (s.sum() + 1e-12)
                b = cfg.family_first_blend
                best_score = -1.0
                for i in in_target:
                    score = b * float(w_plus @ self.train_ap[:, i]) + (1 - b) * float(self.mean_ap[i])
                    if score > best_score:
                        best_score, choice = score, i
                route = "family-first"
            else:
                ratio = best_target / best_all if best_all > 1e-9 else 0.0
                if ratio >= cfg.near_miss_ratio:
                    route = "history rule"          # near miss
                else:
                    route, use_evidence = "soft arbitration", True

        if choice is None:
            score = _minmax(np.array([c[1] for c in cand], dtype=np.float64))
            gamma = float(np.clip(float(cfg.gamma), 0.0, 1.0))
            if use_evidence:
                p = np.array([float(evidence[int(self.families[c[0]])])
                              if 0 <= int(self.families[c[0]]) < len(evidence) else 0.0
                              for c in cand], dtype=np.float64)
                score = (1.0 - gamma) * score + gamma * _minmax(p)
            else:
                g = gamma / 3.0
                h = np.array([float(H[c[0]]) for c in cand], dtype=np.float64)
                score = (1.0 - g) * score + g * _minmax(h)
            choice = cand[int(np.argmax(score))][0]

        selected = self.models[int(choice)]
        self.last_selection = {
            "gate": "open" if evidence is not None else "closed",
            "route": route,
        }
        if verbose:
            print(f"  gate {self.last_selection['gate']}, {route} -> {selected}", flush=True)
        return selected
