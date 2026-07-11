#!/usr/bin/env python3
"""Daily auto-retrain: fetch new released benchmark data, retrain, refresh identity.

Designed to be driven by pm2 (cron_restart) or cron, once per day after the
Poker44 benchmark auto-release (00:05 UTC). Idempotent: if no new data arrived
and the model is current, it exits cleanly without touching the artifact.

Steps:
  1. Sync released benchmark shards (backfill-safe).
  2. Retrain the variant model on everything available.
  3. Regenerate ``model_manifest.json``.
  4. If a git repo is configured, commit code+data+manifest and, on success,
     write the new HEAD back into ``.env`` (POKER44_MODEL_REPO_COMMIT) so the
     served manifest's repo_commit always matches the pushed source — the field
     validators check for the transparency/opaque penalty.

Auto-push is OFF by default (set POKER44_AUTO_PUSH=1 to enable) so credentials
never surprise you; commits are made locally and are ready to push.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
    except Exception:
        pass


def _run(cmd, check=False):
    print(f"[retrain] $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=check)


def _git(*args):
    return _run(["git", *args])


def _bool_env(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


def _update_env_commit(commit: str) -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists() or not commit:
        return
    text = env_path.read_text()
    if re.search(r"^POKER44_MODEL_REPO_COMMIT=.*$", text, flags=re.M):
        text = re.sub(
            r"^POKER44_MODEL_REPO_COMMIT=.*$",
            f"POKER44_MODEL_REPO_COMMIT={commit}",
            text,
            flags=re.M,
        )
    else:
        text += f"\nPOKER44_MODEL_REPO_COMMIT={commit}\n"
    env_path.write_text(text)
    print(f"[retrain] .env POKER44_MODEL_REPO_COMMIT -> {commit[:12]}")


def main() -> int:
    _load_env()
    python = sys.executable

    print(f"[retrain] === {datetime.now(tz=timezone.utc).isoformat()} ===")
    fetch = _run([python, "scripts/fetch_benchmark.py"])
    print(fetch.stdout.strip())
    if fetch.returncode != 0:
        print(f"[retrain] fetch failed:\n{fetch.stderr.strip()}")
        # Still try to train on whatever is cached.

    train = _run([python, "scripts/train.py"])
    print(train.stdout.strip())
    if train.returncode != 0:
        print(f"[retrain] train failed:\n{train.stderr.strip()}")
        return train.returncode

    # Commit code + data + manifest (never the artifact — see .gitignore).
    inside = _git("rev-parse", "--is-inside-work-tree")
    if inside.returncode == 0 and inside.stdout.strip() == "true":
        _git("add", "-A")
        status = _git("status", "--porcelain")
        if status.stdout.strip():
            stamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
            _git("commit", "-m", f"auto-retrain: benchmark refresh {stamp}")
            head = _git("rev-parse", "HEAD").stdout.strip()
            _update_env_commit(head)
            # Refresh manifest again so committed repo_commit matches served one.
            _run([python, "scripts/gen_manifest.py"])
            _git("add", "model_manifest.json", ".env")
            _git("commit", "-m", f"auto-retrain: pin manifest commit {head[:12]}")
            if _bool_env("POKER44_AUTO_PUSH"):
                push = _git("push")
                print(push.stdout.strip() or push.stderr.strip())
            else:
                print("[retrain] committed locally (set POKER44_AUTO_PUSH=1 to auto-push)")
        else:
            print("[retrain] no changes to commit")
    else:
        print("[retrain] not a git repo; skipped commit")

    print("[retrain] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
