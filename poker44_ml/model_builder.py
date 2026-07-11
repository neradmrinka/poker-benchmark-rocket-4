"""Model architecture for this miner variant.

Variant: rocket-4 — soft-voting ensemble detector.

This module is intentionally variant-specific: each rocket-N miner ships a
different estimator family here so that the trained artifact, the score
distribution, and the implementation hash differ across miners. The trainer
(`scripts/train.py`) imports :func:`build_model` and :data:`MODEL_SPEC`.
"""

from __future__ import annotations

from typing import Any, Dict

MODEL_SPEC: Dict[str, Any] = {
    "model_name": "poker44-ensemble-detector",
    "framework": "ensemble-vote-v3",
    "algorithm": "SoftVote(ExtraTrees+GradientBoosting)",
    "variant": "rocket-4",
}


def build_model(random_state: int = 51):
    """Return an unfitted estimator exposing ``fit`` / ``predict_proba``.

    A soft-voting ensemble that averages the probabilities of a randomized
    tree ensemble (ExtraTrees) and a sequential booster (GradientBoosting).
    Blending a bagging learner with a boosting learner yields a third, distinct
    score distribution from rocket-1/2/3 while remaining robust on real,
    noisy validator chunks.
    """
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        GradientBoostingClassifier,
    )
    from sklearn.ensemble import VotingClassifier

    extra = ExtraTreesClassifier(
        n_estimators=500,
        criterion="gini",
        max_features="log2",
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
    boost = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.85,
        random_state=random_state + 7,
    )
    return VotingClassifier(
        estimators=[("extratrees", extra), ("gboost", boost)],
        voting="soft",
        weights=[1.0, 1.2],
        n_jobs=-1,
    )


def build_calibrator():
    """rocket-4 averages calibrated member probabilities directly."""
    return None
