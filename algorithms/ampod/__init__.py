"""
AMP-OD: Active Model Probing for Unsupervised Outlier Model Selection.

A probe-then-commit selector: it reads the scores of 10 inexpensive probe detectors on the
target, turns them into gated detector-family evidence (LOO-FPP), and selects one detector of the
candidate pool by LCB arbitration. It trains no model.
"""

from .config import AMPODConfig
from .selector import AMPODSelector, load_history

__all__ = ["AMPODConfig", "AMPODSelector", "load_history"]
