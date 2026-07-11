#!/usr/bin/env python3
"""Train this miner variant's detector on the released Poker44 benchmark.

Pipeline:
  1. Build a supervised feature matrix from ``data/benchmark`` (released chunks
     with groundTruth labels) using the repo's own feature extractor.
  2. Hold out the most recent source date for honest generalization metrics.
  3. Fit the variant estimator from ``poker44_ml.model_builder.build_model``.
  4. Refit on ALL data and save ``models/current.joblib`` in the exact dict
     schema ``poker44_ml.inference.Poker44Model`` expects.
  5. Regenerate ``model_manifest.json`` so identity + hashes stay consistent.

The saved artifact scores real validator synapse chunks at serve time: the
feature space and per-sub-chunk unit are identical to what the validator sends.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from poker44_ml.benchmark_data import build_feature_matrix, benchmark_dir  # noqa: E402
from poker44_ml.model_builder import MODEL_SPEC, build_calibrator, build_model  # noqa: E402


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
    except Exception:
        pass


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        return ""


def _latest_date(dates):
    return max(dates) if dates else None


def _evaluate(model, X, y):
    """AUC + accuracy without a hard sklearn.metrics import surprise."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    y = np.asarray(y)
    acc = float((pred == y).mean()) if len(y) else 0.0
    # Rank-based AUC (Mann–Whitney), robust and dependency-light.
    pos = proba[y == 1]
    neg = proba[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        auc = float("nan")
    else:
        order = np.argsort(proba)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(proba) + 1)
        auc = float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    return auc, acc


def main() -> int:
    _load_env()
    if not any(benchmark_dir(REPO_ROOT).glob("*.jsonl.gz")):
        print("[train] no benchmark shards in data/benchmark — run scripts/fetch_benchmark.py first")
        return 2

    print(f"[train] variant={MODEL_SPEC['variant']} model={MODEL_SPEC['algorithm']}")
    X_all, y_all, feature_names, dates = build_feature_matrix(REPO_ROOT)
    X_all = np.asarray(X_all, dtype=np.float64)
    y_all = np.asarray(y_all, dtype=int)
    n = len(y_all)
    if n < 40 or len(set(y_all.tolist())) < 2:
        print(f"[train] insufficient data (n={n}, classes={set(y_all.tolist())})")
        return 2
    print(f"[train] examples={n} features={len(feature_names)} "
          f"bots={int(y_all.sum())} humans={int(n - y_all.sum())} dates={len(set(dates))}")

    # Time-based holdout: newest source date -> generalization estimate.
    holdout_date = _latest_date(dates)
    dates_arr = np.asarray(dates)
    train_mask = dates_arr != holdout_date
    holdout_auc = holdout_acc = float("nan")
    if train_mask.sum() >= 30 and (~train_mask).sum() >= 8:
        eval_model = build_model()
        eval_model.fit(X_all[train_mask], y_all[train_mask])
        if len(set(y_all[~train_mask].tolist())) == 2:
            holdout_auc, holdout_acc = _evaluate(eval_model, X_all[~train_mask], y_all[~train_mask])
            print(f"[train] holdout({holdout_date}) auc={holdout_auc:.4f} acc={holdout_acc:.4f}")
        else:
            print(f"[train] holdout({holdout_date}) single-class; skipping metric")

    # Final fit on ALL data for serving.
    model = build_model()
    model.fit(X_all, y_all)
    models = [model]
    weights = [1.0]
    calibrator = build_calibrator()
    if calibrator is not None:
        calibrator.fit(model.predict_proba(X_all)[:, 1].reshape(-1, 1), y_all)

    feature_schema_hash = hashlib.sha256(
        ("|".join(feature_names)).encode("utf-8")
    ).hexdigest()[:16]

    metadata = {
        "model_name": os.getenv("POKER44_MODEL_NAME", MODEL_SPEC["model_name"]),
        "model_version": os.getenv(
            "POKER44_MODEL_VERSION", datetime.now(tz=timezone.utc).strftime("%Y.%m.%d")
        ),
        "framework": os.getenv("POKER44_MODEL_FRAMEWORK", MODEL_SPEC["framework"]),
        "algorithm": MODEL_SPEC["algorithm"],
        "variant": MODEL_SPEC["variant"],
        "benchmark_rows": int(n),
        "holdout_source_dates": [holdout_date] if holdout_date else [],
        "holdout_auc": None if holdout_auc != holdout_auc else round(holdout_auc, 4),
        "holdout_accuracy": None if holdout_acc != holdout_acc else round(holdout_acc, 4),
        "feature_schema_hash": feature_schema_hash,
        "trained_at": datetime.now(tz=timezone.utc).isoformat(),
        "repo_url": os.getenv("POKER44_MODEL_REPO_URL", "").strip()
        or _git("config", "--get", "remote.origin.url"),
        "repo_commit": os.getenv("POKER44_MODEL_REPO_COMMIT", "").strip()
        or _git("rev-parse", "HEAD"),
        "training_data_sources": ["released_training_benchmark"],
    }

    artifact = {
        "models": models,
        "feature_names": feature_names,
        "model_weights": weights,
        "calibrator": calibrator,
        "metadata": metadata,
    }

    out_dir = REPO_ROOT / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "current.joblib"
    import joblib

    tmp = out_path.with_suffix(".tmp")
    joblib.dump(artifact, tmp)
    tmp.replace(out_path)
    print(f"[train] saved {out_path} ({out_path.stat().st_size} bytes)")

    # Keep manifest identity + hashes consistent with the new artifact.
    from scripts.gen_manifest import build_static_manifest

    manifest = build_static_manifest(REPO_ROOT)
    (REPO_ROOT / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[train] manifest refreshed: model={manifest['model_name']} "
          f"artifact_sha256={manifest['artifact_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
