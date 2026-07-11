#!/usr/bin/env python3
"""Regenerate ``model_manifest.json`` for this miner variant.

The published manifest is the miner's *identity attestation*. Validators can
verify every field independently:

* ``repo_url`` / ``repo_commit``  -> the exact public commit this code is from
* ``artifact_sha256``             -> sha256 of the served model artifact
* ``implementation_sha256``       -> content hash of the listed source files
                                     (relative-path + bytes, so it is
                                     reproducible from a fresh clone)
* ``data_attestation``            -> released benchmark only, no private data

Identity is sourced from ``.env`` (POKER44_MODEL_* / repo url+commit), falling
back to the live git checkout, so it is never empty (empty repo_commit is what
triggers the "opaque" transparency penalty).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

# Source files whose bytes define the miner's behaviour. model_builder.py is
# variant-specific, so this list makes each variant's implementation hash differ.
IMPLEMENTATION_FILES: List[str] = [
    "neurons/miner.py",
    "neurons/run_miner.py",
    "poker44_ml/inference.py",
    "poker44_ml/features.py",
    "poker44_ml/model_builder.py",
    "poker44_ml/benchmark_data.py",
    "poker44_ml/stacked.py",
    "poker44_ml/calibration.py",
    "poker44/validator/payload_view.py",
    "scripts/train.py",
]


def _load_env(repo_root: Path) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(repo_root / ".env")
    except Exception:
        pass


def _git(repo_root: Path, *args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=repo_root, check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _normalize_repo_url(url: str) -> str:
    url = (url or "").strip()
    if url.startswith("git@") and ":" in url:
        host, path = url[4:].split(":", 1)
        url = f"https://{host}/{path}"
    if url.endswith(".git"):
        url = url[:-4]
    return url


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_sha256(repo_root: Path, files: List[str]) -> str:
    """Reproducible content hash: relative path + bytes, sorted, over present files."""
    digest = hashlib.sha256()
    for rel in sorted(files):
        path = repo_root / rel
        if not path.is_file():
            continue
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _artifact_meta(repo_root: Path) -> Dict[str, Any]:
    artifact = repo_root / os.getenv("POKER44_MODEL_PATH", "models/current.joblib")
    if not artifact.is_absolute():
        artifact = repo_root / os.getenv("POKER44_MODEL_PATH", "models/current.joblib")
    meta: Dict[str, Any] = {}
    if artifact.is_file():
        meta["artifact_basename"] = artifact.name
        meta["artifact_sha256"] = _sha256_file(artifact)
        meta["inference_mode"] = "local-joblib"
        try:
            import joblib

            payload = joblib.load(artifact)
            m = dict(payload.get("metadata") or {})
            for key in (
                "model_name",
                "model_version",
                "framework",
                "benchmark_rows",
                "holdout_source_dates",
                "trained_at",
                "feature_schema_hash",
                "holdout_auc",
                "holdout_accuracy",
            ):
                if key in m:
                    meta[f"_{key}"] = m[key]
        except Exception:
            pass
    else:
        meta["artifact_sha256"] = ""
        meta["inference_mode"] = "artifact-required"
    return meta


def build_static_manifest(repo_root: Path) -> Dict[str, Any]:
    _load_env(repo_root)
    repo_commit = os.getenv("POKER44_MODEL_REPO_COMMIT", "").strip() or _git(
        repo_root, "rev-parse", "HEAD"
    )
    repo_url = _normalize_repo_url(
        os.getenv("POKER44_MODEL_REPO_URL", "").strip()
        or _git(repo_root, "config", "--get", "remote.origin.url")
    )
    art = _artifact_meta(repo_root)

    model_name = os.getenv("POKER44_MODEL_NAME", art.get("_model_name", "poker44-detector"))
    model_version = os.getenv(
        "POKER44_MODEL_VERSION", str(art.get("_model_version", "1"))
    )
    framework = os.getenv(
        "POKER44_MODEL_FRAMEWORK", str(art.get("_framework", "benchmark-supervised"))
    )
    training_statement = os.getenv(
        "POKER44_MODEL_TRAINING_DATA_STATEMENT",
        "Trained on the released Poker44 training benchmark (api.poker44.net) "
        "with groundTruth labels. Auto-retrained daily as new benchmark data is "
        "released. No validator-private evaluation data used.",
    )
    attestation = os.getenv(
        "POKER44_MODEL_PRIVATE_DATA_ATTESTATION",
        "No validator-private data used. Supervised on released benchmark labels only.",
    )

    manifest: Dict[str, Any] = {
        "schema_version": "1",
        "open_source": True,
        "model_name": model_name,
        "model_version": model_version,
        "framework": framework,
        "license": os.getenv("POKER44_MODEL_LICENSE", "MIT"),
        "repo_url": repo_url,
        "repo_commit": repo_commit,
        "artifact_basename": art.get("artifact_basename", "current.joblib"),
        "artifact_sha256": art.get("artifact_sha256", ""),
        "implementation_sha256": implementation_sha256(repo_root, IMPLEMENTATION_FILES),
        "implementation_files": [
            rel for rel in IMPLEMENTATION_FILES if (repo_root / rel).is_file()
        ],
        "inference_mode": art.get("inference_mode", "local-joblib"),
        "training_data_statement": training_statement,
        "training_data_sources": ["released_training_benchmark"],
        "private_data_attestation": attestation,
        "data_attestation": attestation,
    }
    for key in ("benchmark_rows", "holdout_source_dates", "trained_at", "feature_schema_hash",
                "holdout_auc", "holdout_accuracy"):
        if f"_{key}" in art:
            manifest[key] = art[f"_{key}"]
    return manifest


def main() -> int:
    manifest = build_static_manifest(REPO_ROOT)
    out = REPO_ROOT / "model_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[gen_manifest] wrote {out}")
    print(
        f"  model={manifest['model_name']} v{manifest['model_version']} "
        f"framework={manifest['framework']}"
    )
    print(f"  repo={manifest['repo_url']} commit={manifest['repo_commit'][:12] or '(none)'}")
    print(f"  artifact_sha256={manifest['artifact_sha256'][:16] or '(missing)'}")
    print(f"  implementation_sha256={manifest['implementation_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
