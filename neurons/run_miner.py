#!/usr/bin/env python3
"""Env-driven launcher for the Poker44 miner.

`neurons/miner.py` builds its bittensor config from argv and does not read the
`.env` file itself. This launcher is the single source of truth: it loads
`.env`, maps the POKER44_* settings onto the bittensor CLI flags the config
parser understands, guarantees the model manifest identity is never empty
(empty repo_commit == "opaque" transparency penalty), points the predictor at
the trained artifact, then hands off to the Miner.

Run directly (`python neurons/run_miner.py`) or via pm2 (see ecosystem.config.js).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))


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


def _ensure_identity() -> None:
    """Backfill repo_commit / repo_url from the live checkout when unset.

    Guarantees the runtime manifest carries a valid commit hash and repo URL so
    `evaluate_manifest_compliance` reports 'transparent', not 'opaque'.
    """
    if not os.getenv("POKER44_MODEL_REPO_COMMIT", "").strip():
        head = _git("rev-parse", "HEAD")
        if head:
            os.environ["POKER44_MODEL_REPO_COMMIT"] = head
    if not os.getenv("POKER44_MODEL_REPO_URL", "").strip():
        url = _git("config", "--get", "remote.origin.url")
        if url:
            os.environ["POKER44_MODEL_REPO_URL"] = url
    # Serve the trained artifact by default (miner falls back to heuristic if absent).
    os.environ.setdefault("POKER44_MODEL_PATH", str(REPO_ROOT / "models" / "current.joblib"))


def _build_argv() -> list[str]:
    argv = [sys.argv[0]]
    wallet_name = os.getenv("POKER44_WALLET_NAME")
    wallet_hotkey = os.getenv("POKER44_WALLET_HOTKEY")
    netuid = os.getenv("POKER44_NETUID")
    axon_port = os.getenv("POKER44_AXON_PORT")
    network = os.getenv("POKER44_SUBTENSOR_NETWORK", "finney")
    chain_endpoint = os.getenv("POKER44_SUBTENSOR_CHAIN_ENDPOINT")

    if wallet_name:
        argv += ["--wallet.name", wallet_name]
    if wallet_hotkey:
        argv += ["--wallet.hotkey", wallet_hotkey]
    if netuid:
        argv += ["--netuid", netuid]
    if axon_port:
        argv += ["--axon.port", axon_port]
    if network:
        argv += ["--subtensor.network", network]
    if chain_endpoint:
        argv += ["--subtensor.chain_endpoint", chain_endpoint]
    if os.getenv("POKER44_LOGGING_DEBUG", "0").strip().lower() in {"1", "true", "yes", "on"}:
        argv += ["--logging.debug"]
    # Pass through any extra raw flags provided on the command line.
    argv += sys.argv[1:]
    return argv


def main() -> int:
    _load_env()
    _ensure_identity()
    sys.argv = _build_argv()

    import bittensor as bt

    from neurons.miner import Miner

    bt.logging.info(
        "Launcher | "
        f"wallet={os.getenv('POKER44_WALLET_NAME')}/{os.getenv('POKER44_WALLET_HOTKEY')} "
        f"netuid={os.getenv('POKER44_NETUID')} axon_port={os.getenv('POKER44_AXON_PORT')} "
        f"repo_commit={os.getenv('POKER44_MODEL_REPO_COMMIT', '')[:12]} "
        f"model_path={os.getenv('POKER44_MODEL_PATH')}"
    )
    with Miner() as miner:
        bt.logging.info("Poker44 miner running (env-launched)...")
        import time

        while True:
            bt.logging.info(
                f"Miner UID: {miner.uid} | Incentive: {miner.metagraph.I[miner.uid]}"
            )
            time.sleep(5 * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
