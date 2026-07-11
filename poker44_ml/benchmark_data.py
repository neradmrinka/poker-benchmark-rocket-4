"""Poker44 benchmark dataset client + feature-matrix builder.

Pulls the *released* training benchmark from the public Poker44 API
(``api.poker44.net``) — the same released, labelled data referenced in the
model manifest — and turns it into a supervised feature matrix using the
repo's own :func:`poker44_ml.features.chunk_features` extractor (so training
features are byte-identical to what the miner computes at serve time).

Only released benchmark labels are used. No validator-private evaluation data
is touched — see the data attestation in ``model_manifest.json``.

Layout on disk (all under ``data/`` so it is committed / pushed for
transparency; the trained artifact itself is NOT committed — see .gitignore):

    data/benchmark/<sourceDate>.jsonl.gz   # one released chunk record per line
    data/benchmark/index.json              # {sourceDate: {chunkHashes, rows}}
"""

from __future__ import annotations

import gzip
import json
import os
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from poker44_ml.features import chunk_features

API_BASE = os.getenv("POKER44_BENCHMARK_API", "https://api.poker44.net")
BENCHMARK_META = "/api/v1/benchmark"
BENCHMARK_CHUNKS = "/api/v1/benchmark/chunks"
# Released benchmark started around mid-May 2026; earliest safe backfill anchor.
EARLIEST_SOURCE_DATE = os.getenv("POKER44_BENCHMARK_EARLIEST", "2026-05-13")
PAGE_LIMIT = 24  # server's defaultChunkLimit; larger values 422.


def _http_json(url: str, *, retries: int = 3, timeout: int = 40) -> Dict[str, Any] | None:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "poker44-miner/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            if err.code == 422:  # date has no release / invalid params
                return None
            last_err = err
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last_err = err
        time.sleep(1.5 * (attempt + 1))
    if last_err is not None:
        print(f"[benchmark] giving up on {url}: {last_err}")
    return None


def latest_source_date() -> str | None:
    payload = _http_json(f"{API_BASE}{BENCHMARK_META}")
    if not payload or not payload.get("success"):
        return None
    return payload.get("data", {}).get("latestSourceDate")


def fetch_source_date(source_date: str) -> List[Dict[str, Any]]:
    """Return the list of released chunk records for one source date (deduped)."""
    records: List[Dict[str, Any]] = []
    seen: set[str] = set()
    cursor: str | None = None
    for _ in range(50):  # hard page cap; releases are far smaller than this
        url = f"{API_BASE}{BENCHMARK_CHUNKS}?sourceDate={source_date}&limit={PAGE_LIMIT}"
        if cursor:
            url += f"&cursor={cursor}"
        payload = _http_json(url)
        if not payload or not payload.get("success"):
            break
        data = payload.get("data", {})
        chunks = data.get("chunks") or []
        new = 0
        for chunk in chunks:
            cid = chunk.get("chunkId")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            records.append(chunk)
            new += 1
        next_cursor = data.get("nextCursor")
        if new == 0 or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return records


def _date_range(start: str, end: str) -> List[str]:
    d0 = datetime.strptime(start, "%Y-%m-%d").date()
    d1 = datetime.strptime(end, "%Y-%m-%d").date()
    out: List[str] = []
    cur = d0
    while cur <= d1:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def benchmark_dir(repo_root: Path) -> Path:
    return repo_root / "data" / "benchmark"


def _shard_path(repo_root: Path, source_date: str) -> Path:
    return benchmark_dir(repo_root) / f"{source_date}.jsonl.gz"


def sync_benchmark(
    repo_root: Path,
    *,
    start: str | None = None,
    end: str | None = None,
    refetch_latest: bool = True,
) -> Dict[str, Any]:
    """Download any missing / stale daily shards into ``data/benchmark``.

    Returns a summary dict. Existing shards are skipped unless the date is the
    latest release (which we always refetch, since it can grow through the day).
    """
    out_dir = benchmark_dir(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    end = end or latest_source_date() or datetime.now(tz=timezone.utc).date().isoformat()
    start = start or EARLIEST_SOURCE_DATE
    summary = {"downloaded": [], "skipped": [], "empty": [], "total_records": 0}

    for source_date in _date_range(start, end):
        shard = _shard_path(repo_root, source_date)
        is_latest = source_date == end
        if shard.exists() and not (is_latest and refetch_latest):
            summary["skipped"].append(source_date)
            continue
        records = fetch_source_date(source_date)
        if not records:
            summary["empty"].append(source_date)
            continue
        tmp = shard.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        tmp.replace(shard)
        summary["downloaded"].append(source_date)
        summary["total_records"] += len(records)
    _write_index(repo_root)
    return summary


def _write_index(repo_root: Path) -> None:
    out_dir = benchmark_dir(repo_root)
    index: Dict[str, Any] = {"generated_at": datetime.now(tz=timezone.utc).isoformat(), "dates": {}}
    for shard in sorted(out_dir.glob("*.jsonl.gz")):
        source_date = shard.name.split(".", 1)[0]
        n_records = n_sub = n_bot = 0
        for record in _iter_shard(shard):
            n_records += 1
            labels = record.get("groundTruth") or []
            n_sub += len(labels)
            n_bot += int(sum(1 for v in labels if int(v) == 1))
        index["dates"][source_date] = {
            "records": n_records,
            "sub_chunks": n_sub,
            "bots": n_bot,
            "humans": n_sub - n_bot,
        }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True))


def _iter_shard(shard: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(shard, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def iter_examples(
    repo_root: Path,
    *,
    exclude_dates: Iterable[str] = (),
) -> Iterable[Tuple[List[dict], int, str]]:
    """Yield ``(sub_chunk_hands, label, source_date)`` for every labelled example.

    Each released record holds ``chunks`` (list of sub-chunks, each a list of
    hands) aligned with ``groundTruth`` (1=bot, 0=human). We emit one training
    example per sub-chunk — exactly the unit the validator scores.
    """
    exclude = set(exclude_dates)
    for shard in sorted(benchmark_dir(repo_root).glob("*.jsonl.gz")):
        source_date = shard.name.split(".", 1)[0]
        if source_date in exclude:
            continue
        for record in _iter_shard(shard):
            sub_chunks = record.get("chunks") or []
            labels = record.get("groundTruth") or []
            for sub_chunk, label in zip(sub_chunks, labels):
                if isinstance(sub_chunk, list) and sub_chunk:
                    yield sub_chunk, int(label), source_date


def build_feature_matrix(
    repo_root: Path,
    *,
    exclude_dates: Iterable[str] = (),
    feature_names: List[str] | None = None,
) -> Tuple[List[List[float]], List[int], List[str], List[str]]:
    """Return ``(X, y, feature_names, source_dates)`` over all cached benchmark data."""
    rows: List[Dict[str, float]] = []
    y: List[int] = []
    dates: List[str] = []
    key_union: set[str] = set()
    for sub_chunk, label, source_date in iter_examples(repo_root, exclude_dates=exclude_dates):
        feats = chunk_features(sub_chunk)
        feats["hand_count"] = float(len(sub_chunk))
        rows.append(feats)
        y.append(int(label))
        dates.append(source_date)
        key_union.update(feats.keys())

    if feature_names is None:
        feature_names = sorted(key_union)
    X = [[float(row.get(name, 0.0)) for name in feature_names] for row in rows]
    return X, y, feature_names, dates
