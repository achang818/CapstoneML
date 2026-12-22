from __future__ import annotations

"""Plot a single journey's predicted success probability over time.

Given a specific journey id, this script:
  1) Loads a cached semimarkov3 counts artifact (joblib)
  2) Extracts the journey's event timeline from one or more event-log CSVs
  3) For each observed event, computes P(success within next K events)
     under the semi-Markov DP solver (optionally with age/session conditioning)
  4) Writes a per-event CSV and a PNG line plot.

This is meant for debugging/interpretability: you can see how predictions evolve
as a journey accumulates events and time.

Example:
  python plot_journey_success_over_time.py \
    --event-logs data/dat_train1.csv \
    --counts-cache artifacts/semimarkov_counts.joblib \
    --journey-id "15849251 383997507" \
    --horizon-k 12 \
    --gap-k 100 \
    --age-k 50 --session-k 50 \
    --output-png outputs/journey_15849251_383997507.png
"""

import argparse
import logging
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import semimarkov3 as sm
from preprocessing import SUCCESS_EVENT, canonicalize_event_name, load_event_definitions, normalize_event_log_columns


LOGGER = logging.getLogger(__name__)


def _parse_paths(csvs: str) -> List[Path]:
    parts = [p.strip() for p in str(csvs).split(",") if p.strip()]
    return [Path(p) for p in parts]


def _load_counts_from_cache(cache_path: Path) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    blob = joblib.load(cache_path)
    if isinstance(blob, dict) and "counts" in blob:
        key = blob.get("cache_key")
        key2: Dict[str, Any] = key if isinstance(key, dict) else {}
        # Keep semimarkov3 gap bins consistent with the artifact.
        if "gap_bin_edges_seconds" in key2:
            try:
                sm._set_gap_bins([int(x) for x in key2["gap_bin_edges_seconds"]])
            except Exception as exc:
                LOGGER.warning("Could not apply cached gap bins from artifact (%s)", exc)
        return tuple(blob["counts"]), key2

    if isinstance(blob, tuple):
        return tuple(blob), {}

    raise ValueError(f"Unrecognized counts cache format: {cache_path}")


def _iter_events_for_id(
    paths: Sequence[Path],
    *,
    journey_id: str,
    chunksize: int,
) -> Iterable[Tuple[pd.Timestamp, str]]:
    target = str(journey_id).strip()
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(str(path))

        header = pd.read_csv(path, nrows=0)
        # Reuse semimarkov3's minimal-column heuristics when possible.
        try:
            usecols = sm._choose_usecols_from_header(list(header.columns))
        except Exception:
            usecols = None

        reader = pd.read_csv(path, usecols=usecols or None, chunksize=int(chunksize), low_memory=False)
        for chunk in reader:
            normalized = normalize_event_log_columns(chunk)
            if normalized.empty:
                continue

            normalized = normalized[normalized["user_id"].astype(str).str.strip() == target]
            if normalized.empty:
                continue

            normalized["event_time"] = pd.to_datetime(normalized["event_time"], errors="coerce")
            normalized = normalized.dropna(subset=["event_time", "event_name"])
            if normalized.empty:
                continue

            normalized = normalized.sort_values(["event_time"], kind="mergesort")
            for t, name in normalized[["event_time", "event_name"]].itertuples(index=False):
                yield pd.Timestamp(t), str(name)


def _bin_by_edges_int(x: int, edges: Sequence[int]) -> int:
    return int(sm._bin_by_edges_int(int(x), [int(e) for e in edges]))


def _bin_by_edges_float(x: float, edges: Sequence[int]) -> int:
    return int(sm._bin_by_edges_float(float(x), [int(e) for e in edges]))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot predicted success probability for one journey over time")
    ap.add_argument("--config", type=str, default="configs/train_config.yaml")
    ap.add_argument(
        "--event-logs",
        type=str,
        default="data/dat_train1.csv,data/dat_train2.csv",
        help="Comma-separated event log CSV(s) to read the journey from",
    )
    ap.add_argument(
        "--counts-cache",
        type=str,
        default="artifacts/semimarkov_counts.joblib",
        help="Path to semimarkov3 counts artifact (joblib).",
    )
    ap.add_argument("--journey-id", type=str, required=True, help="Journey/user id (must match normalized user_id)")

    ap.add_argument("--horizon-k", type=int, default=12)
    ap.add_argument("--gap-k", type=float, default=100.0)
    ap.add_argument("--age-k", type=float, default=50.0)
    ap.add_argument("--session-k", type=float, default=50.0)

    ap.add_argument(
        "--use-age-session-bins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to use age/session conditioning if the artifact contains it.",
    )

    ap.add_argument("--chunksize", type=int, default=250_000)
    ap.add_argument("--output-csv", type=str, default="", help="Optional per-event output CSV path")
    ap.add_argument("--output-png", type=str, default="", help="Optional output PNG path")
    ap.add_argument("--title", type=str, default="", help="Optional plot title")

    ap.add_argument("--backoff-k3", type=float, default=sm.BACKOFF_K3)
    ap.add_argument("--backoff-k2", type=float, default=sm.BACKOFF_K2)
    ap.add_argument("--backoff-k1", type=float, default=sm.BACKOFF_K1)

    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    # Set global backoff weights in semimarkov3 module.
    sm.BACKOFF_K3 = float(args.backoff_k3)
    sm.BACKOFF_K2 = float(args.backoff_k2)
    sm.BACKOFF_K1 = float(args.backoff_k1)

    counts_cache = Path(str(args.counts_cache))
    if not counts_cache.exists():
        raise FileNotFoundError(str(counts_cache))

    counts, cache_key = _load_counts_from_cache(counts_cache)

    if len(counts) == 14:
        (
            trigram_counts,
            trigram_totals,
            trigram_gap_counts,
            trigram_gap_totals,
            gap_trans_counts,
            gap_trans_totals,
            bigram_counts,
            bigram_totals,
            unigram_cond_counts,
            unigram_cond_totals,
            unigram_next,
            _ongoing_contexts,
            _ongoing_gap_bins,
            _global_latest,
        ) = counts
        trigram_gap_agesess_counts = {}
        trigram_gap_agesess_totals = Counter()
    elif len(counts) == 18:
        (
            trigram_counts,
            trigram_totals,
            trigram_gap_counts,
            trigram_gap_totals,
            trigram_gap_agesess_counts,
            trigram_gap_agesess_totals,
            gap_trans_counts,
            gap_trans_totals,
            bigram_counts,
            bigram_totals,
            unigram_cond_counts,
            unigram_cond_totals,
            unigram_next,
            _ongoing_contexts,
            _ongoing_gap_bins,
            _ongoing_age_bins,
            _ongoing_session_age_bins,
            _global_latest,
        ) = counts
    else:
        raise ValueError(f"Expected 14- or 18-tuple artifact, got len={len(counts)}")

    cfg = sm._load_yaml_config(Path(str(args.config)))
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}
    event_definitions_path = Path(str(data_cfg.get("event_definitions_path", "event_definitions.csv")))
    success_event = str(data_cfg.get("success_event", SUCCESS_EVENT))

    event_defs = load_event_definitions(str(event_definitions_path))
    from preprocessing import UNK_TOKEN, build_vocab  # local import

    vocab = build_vocab(list(event_defs["event_name"].astype(str)) + [sm.INACTIVE_EVENT])
    pad_id = int(vocab[sm.PAD_TOKEN])
    unk_id = int(vocab[UNK_TOKEN])

    candidate_event_ids = sorted({int(v) for v in vocab.values() if int(v) != pad_id})

    success_name = canonicalize_event_name(str(success_event))
    success_id_raw = vocab.get(success_name)
    if success_id_raw is None:
        raise ValueError(f"success_event '{success_event}' not found in vocab")
    success_id = int(success_id_raw)
    inactive_id = int(vocab[sm.INACTIVE_EVENT])

    # Build full context state space (same as semimarkov3 main/sweep).
    context_ids = sorted({int(v) for v in vocab.values()})
    all_contexts: List[sm.Context3] = [(int(a), int(b), int(c)) for a, b, c in product(context_ids, repeat=3)]

    # Pull the journey timeline.
    paths = _parse_paths(args.event_logs)
    events = list(_iter_events_for_id(paths, journey_id=str(args.journey_id), chunksize=int(args.chunksize)))
    if not events:
        raise ValueError(
            "No events found for that journey id in the provided event logs. "
            "Tip: the id must match normalize_event_log_columns(user_id)."
        )
    events = sorted(events, key=lambda x: x[0])

    start_time = events[0][0]

    # Resolve bin edges (prefer artifact cache_key when present).
    age_edges = cache_key.get("age_bin_edges_events", sm.AGE_BIN_EDGES_EVENTS_DEFAULT)
    sess_edges = cache_key.get("session_age_edges_seconds", sm.SESSION_AGE_EDGES_SECONDS_DEFAULT)

    # Precompute which (age_bin, session_bin) pairs we need along this journey.
    prefixes: List[Dict[str, Any]] = []
    last3: List[int] = []
    prev_time: pd.Timestamp | None = None

    for i, (t, name) in enumerate(events):
        canonical = canonicalize_event_name(str(name))
        eid = int(vocab.get(canonical, unk_id))

        if prev_time is None:
            gap_bin = int(sm.GAP_BIN_PAD)
            gap_seconds = float("nan")
        else:
            gap_seconds = float((t - prev_time).total_seconds())
            gap_bin = int(sm._gap_to_bin(gap_seconds))

        last3.append(int(eid))
        if len(last3) > 3:
            last3 = last3[-3:]

        # Context is last 3 event IDs with PAD-left-padding for early prefixes.
        if len(last3) >= 3:
            ctx3 = (int(last3[-3]), int(last3[-2]), int(last3[-1]))
        elif len(last3) == 2:
            ctx3 = (int(pad_id), int(last3[0]), int(last3[1]))
        else:
            ctx3 = (int(pad_id), int(pad_id), int(last3[0]))

        n_events = int(i + 1)
        age_bin = _bin_by_edges_int(n_events, age_edges)
        sess_age_s = float((t - start_time).total_seconds())
        sess_bin = _bin_by_edges_float(sess_age_s, sess_edges)

        prefixes.append(
            {
                "event_index": int(i),
                "event_time": pd.Timestamp(t),
                "time_since_start_seconds": float(sess_age_s),
                "event_name": str(canonical),
                "gap_seconds": float(gap_seconds),
                "gap_bin": int(gap_bin),
                "ctx0": int(ctx3[0]),
                "ctx1": int(ctx3[1]),
                "ctx2": int(ctx3[2]),
                "age_bin": int(age_bin),
                "session_age_bin": int(sess_bin),
            }
        )

        prev_time = pd.Timestamp(t)

    needed_pairs = sorted({(int(r["age_bin"]), int(r["session_age_bin"])) for r in prefixes})
    LOGGER.info("Journey has %d events, %d distinct (age_bin,session_bin) states", len(prefixes), len(needed_pairs))

    use_cond = bool(args.use_age_session_bins) and (len(counts) == 18)

    # Build marginal conditioned counts once if conditioning is enabled.
    age_counts_by_a: Dict[int, Dict[Tuple[sm.Context3, sm.GapBin], Counter[int]]] = {}
    age_totals_by_a: Dict[int, Counter[Tuple[sm.Context3, sm.GapBin]]] = {}
    sess_counts_by_s: Dict[int, Dict[Tuple[sm.Context3, sm.GapBin], Counter[int]]] = {}
    sess_totals_by_s: Dict[int, Counter[Tuple[sm.Context3, sm.GapBin]]] = {}

    if use_cond:
        needed_age_bins = {int(a) for (a, _s) in needed_pairs}
        needed_sess_bins = {int(s) for (_a, s) in needed_pairs}
        (
            age_counts_by_a,
            age_totals_by_a,
            sess_counts_by_s,
            sess_totals_by_s,
        ) = sm._build_marginal_gap_counts_from_agesess(
            trigram_gap_agesess_counts=trigram_gap_agesess_counts,
            trigram_gap_agesess_totals=trigram_gap_agesess_totals,
            needed_age_bins=needed_age_bins,
            needed_session_age_bins=needed_sess_bins,
        )
    elif bool(args.use_age_session_bins) and len(counts) != 18:
        LOGGER.warning("Conditioning requested but artifact has no age/session tables; falling back to gap-only")

    # Solve DP once per needed (age_bin, session_bin).
    ctx_to_idx: Dict[sm.Context3, int] | None = None
    p_by_pair: Dict[Tuple[int, int], np.ndarray] = {}

    for a, s in needed_pairs:
        if use_cond:
            age_counts2 = age_counts_by_a.get(int(a), {})
            age_totals2 = age_totals_by_a.get(int(a), Counter())
            sess_counts2 = sess_counts_by_s.get(int(s), {})
            sess_totals2 = sess_totals_by_s.get(int(s), Counter())
        else:
            age_counts2 = None
            age_totals2 = None
            sess_counts2 = None
            sess_totals2 = None

        ctx_to_idx_tmp, p_mat_tmp = sm._compute_success_within_k_full_semimarkov(
            contexts=all_contexts,
            candidate_next_event_ids=candidate_event_ids,
            trigram_counts=trigram_counts,
            trigram_totals=trigram_totals,
            trigram_gap_counts=trigram_gap_counts,
            trigram_gap_totals=trigram_gap_totals,
            trigram_gap_counts_age=age_counts2,
            trigram_gap_totals_age=age_totals2,
            age_k=float(args.age_k),
            trigram_gap_counts_session=sess_counts2,
            trigram_gap_totals_session=sess_totals2,
            session_k=float(args.session_k),
            gap_trans_counts=gap_trans_counts,
            gap_trans_totals=gap_trans_totals,
            bigram_counts=bigram_counts,
            bigram_totals=bigram_totals,
            unigram_cond_counts=unigram_cond_counts,
            unigram_cond_totals=unigram_cond_totals,
            unigram_next=unigram_next,
            success_event_id=int(success_id),
            inactive_event_id=int(inactive_id),
            horizon_k=int(args.horizon_k),
            gap_k=float(args.gap_k),
            include_pad_gap_state=True,
        )
        if ctx_to_idx is None:
            ctx_to_idx = ctx_to_idx_tmp
        p_by_pair[(int(a), int(s))] = p_mat_tmp

    if ctx_to_idx is None:
        raise RuntimeError("DP solve did not produce a context index")

    # Compute per-event predictions.
    out_rows: List[Dict[str, Any]] = []
    for r in prefixes:
        ctx = (int(r["ctx0"]), int(r["ctx1"]), int(r["ctx2"]))
        gi = int(r["gap_bin"])
        a = int(r["age_bin"])
        s = int(r["session_age_bin"])

        p_mat = p_by_pair.get((a, s))
        if p_mat is None:
            # Shouldn't happen, but be defensive.
            p_mat = next(iter(p_by_pair.values()))

        ctxi = int(ctx_to_idx.get(ctx, 0))
        if gi < 0 or gi >= int(p_mat.shape[1]):
            gi = int(min(max(gi, 0), int(p_mat.shape[1]) - 1))
        p = float(p_mat[ctxi, gi])

        out_rows.append(
            {
                "journey_id": str(args.journey_id),
                "event_index": int(r["event_index"]),
                "event_time": pd.Timestamp(r["event_time"]),
                "time_since_start_seconds": float(r["time_since_start_seconds"]),
                "event_name": str(r["event_name"]),
                "gap_seconds": float(r["gap_seconds"]),
                "gap_bin": int(r["gap_bin"]),
                "age_bin": int(a),
                "session_age_bin": int(s),
                "p_success_within_k": float(p),
            }
        )

    df = pd.DataFrame(out_rows)

    df["event_time"] = pd.to_datetime(df["event_time"])
    # Default output names.
    safe_id = str(args.journey_id).strip().replace("/", "_").replace("\\", "_").replace(" ", "_")
    out_csv = Path(str(args.output_csv)) if str(args.output_csv).strip() else Path(f"outputs/journey_{safe_id}_p_over_time.csv")
    out_png = Path(str(args.output_png)) if str(args.output_png).strip() else Path(f"outputs/journey_{safe_id}_p_over_time.png")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_csv, index=False)
    LOGGER.info("Wrote per-event CSV to %s", out_csv)

    # Plot
    plt.figure(figsize=(12, 4))
    plt.plot(df["event_time"], df["p_success_within_k"], marker="o", linewidth=1.5)
    plt.ylim(-0.01, 1.01)
    plt.ylabel("P(success within k)")
    plt.xlabel("Event Time")

    title = str(args.title).strip()
    if not title:
        title = f"Journey {args.journey_id}: P(success within {int(args.horizon_k)} events)"
    plt.title(title)

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    LOGGER.info("Wrote plot to %s", out_png)


if __name__ == "__main__":
    main()
