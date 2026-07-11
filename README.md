# poker44-ensemble-detector (rocket-4)

Poker bot-detection miner for **Bittensor SN126 (Poker44)**. Scores each
validator-supplied chunk of hands with a per-chunk risk in `[0,1]`
(higher = more bot-like).

## Model
- **Architecture:** Soft-voting ensemble (ExtraTrees + GradientBoosting)
- **Framework tag:** `ensemble-vote-v3`
- **Features:** 300 behavioural features per chunk from
  `poker44_ml/features.py` — the exact extractor used at serve time, so
  training and inference features are identical.
- **Artifact:** `models/current.joblib` (loaded by `poker44_ml/inference.py`).

This is one of four sibling miners; each uses a **different estimator family**,
so their artifacts, score distributions, and manifests are all distinct.

## Data & training
- **Source:** the *released* Poker44 training benchmark
  (`api.poker44.net/api/v1/benchmark`) with `groundTruth` labels only.
- **No validator-private evaluation data is used** (see `model_manifest.json`
  → `data_attestation`).
- **Auto-retrain:** `scripts/retrain.py` runs daily (pm2 cron, 00:20 UTC),
  pulls newly released benchmark data, retrains, and refreshes the manifest.
- Cached benchmark data lives under `data/benchmark/` and **is committed** for
  transparency; the model artifact itself is regenerated, not committed.

## Transparency / identity
`model_manifest.json` is regenerated on every train (`scripts/gen_manifest.py`)
and every field is independently verifiable:
`repo_url`, `repo_commit`, `artifact_sha256`, `implementation_sha256`,
and the data attestation. The running miner emits the same manifest to
validators and reports a `transparent` compliance status.

## Run
```bash
pm2 start ecosystem.config.js      # miner + daily retrain
# or directly:
python neurons/run_miner.py        # reads .env for wallet/port/identity
```
Configuration (wallet, hotkey, netuid, axon port, repo identity) is read from
`.env`.
