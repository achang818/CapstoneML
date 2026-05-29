from __future__ import annotations

"""Hyperparameter tuning for semimarkov3 using cached count artifacts.

This script is the semi-Markov analogue of tune_markov3.py, but it avoids
re-streaming the training CSV(s) for every hyperparameter setting by loading the
count artifact produced by semimarkov3.py.

Workflow
--------
1) Load (or build) cached count artifacts for a train log set.
2) Identify ids that are ongoing at the end of train.
3) Use an eval log as continuation and label each ongoing id by whether the
   success event occurs within the next K events in eval.
4) Grid-search hyperparameters and report log-loss + Brier.

Notes
-----
- Labels are event-count horizon labels ("within next k events"), not time-based.
- The DP solver in semimarkov3 currently builds the full context state space
  (|vocab|^3), which can be expensive. The cache eliminates re-counting cost but
  not DP cost.

Example
-------
# 1) Build the artifact once (or let this script build it)
python semimarkov3.py --event-logs data/dat_train1.csv \
  --counts-cache artifacts/semimarkov_counts.joblib \
  --output outputs/_tmp.csv --transitions-output outputs/_tmp_trans.csv

# 2) Tune on eval continuation
python tune_semimarkov3.py \
  --counts-cache artifacts/semimarkov_counts.joblib \
  --eval-log data/dat_train2.csv \
  --k-list 5,10,20 \
  --gap-k-list 5,10,20,50 \
  --k3-list 10,20,50 \
  --k2-list 10,20,50 \
  --k1-list 10,20,50 \
  --balanced
"""

import argparse
import itertools
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

import semimarkov3 as sm
from preprocessing import SUCCESS_EVENT, canonicalize_event_name, load_event_definitions


def _parse_int_list(s: str) -> List[int]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    return [int(p) for p in parts]


def _parse_float_list(s: str) -> List[float]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    return [float(p) for p in parts]


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-12
    p2 = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return float(-(y * np.log(p2) + (1.0 - y) * np.log(1.0 - p2)).mean())


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    p2 = p.astype(np.float64)
    y2 = y.astype(np.float64)
    return float(np.mean((p2 - y2) ** 2))


def _iter_eval_labels(
    *,
    eval_log: Path,
    ongoing_ids: set[str],
    success_event: str,
    max_k: int,
    chunksize: int,
) -> Dict[str, int]:
    """Return labels for each ongoing id: 1 if success occurs within max_k events in eval."""
    success_name = canonicalize_event_name(str(success_event))

    steps_seen: Dict[str, int] = {uid: 0 for uid in ongoing_ids}
    label: Dict[str, int] = {uid: 0 for uid in ongoing_ids}

    # Iterate eval events in order (assumes sorted within id or you choose skip/error policies upstream).
    for user_id, _event_time, event_name in sm._iter_normalized_events(eval_log, chunksize=int(chunksize)):
        if user_id not in steps_seen:
            continue
        if steps_seen[user_id] >= int(max_k):
            continue

        steps_seen[user_id] += 1
        if canonicalize_event_name(str(event_name)) == success_name:
            label[user_id] = 1
            # Stop tracking after success
            steps_seen[user_id] = int(max_k)

    return label


def _balanced_subset(
    ids: Sequence[str],
    labels: Dict[str, int],
    *,
    seed: int,
) -> List[str]:
    pos = [i for i in ids if int(labels.get(i, 0)) == 1]
    neg = [i for i in ids if int(labels.get(i, 0)) == 0]
    if not pos or not neg:
        return list(ids)

    rng = np.random.default_rng(int(seed))
    n = int(min(len(pos), len(neg)))
    pos_s = list(rng.choice(pos, size=n, replace=False))
    neg_s = list(rng.choice(neg, size=n, replace=False))
    return pos_s + neg_s


def _load_counts_from_cache(cache_path: Path) -> Tuple[Any, ...]:
    blob = joblib.load(cache_path)
    if isinstance(blob, dict) and "counts" in blob:
        cache_key = blob.get("cache_key")
        if isinstance(cache_key, dict) and "gap_bin_edges_seconds" in cache_key:
            sm._set_gap_bins([int(x) for x in cache_key["gap_bin_edges_seconds"]])
        return tuple(blob["counts"])
    if isinstance(blob, tuple):
        return blob
    raise ValueError(f"Unrecognized cache format in {cache_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune semimarkov3 hyperparameters using cached count artifacts")
    p.add_argument("--config", type=str, default="configs/train_config.yaml")

    p.add_argument(
        "--counts-cache",
        type=str,
        default="artifacts/semimarkov_counts.joblib",
        help="Path to semimarkov3 count artifact (joblib).",
    )
    p.add_argument(
        "--train-logs",
        type=str,
        default="",
        help=(
            "Optional comma-separated train logs to build the artifact if it doesn't exist. "
            "If omitted, the script requires --counts-cache to exist."
        ),
    )
    p.add_argument("--eval-log", type=str, required=True, help="Eval continuation log CSV")

    p.add_argument("--k-list", type=str, default="5,10,20")
    p.add_argument("--gap-k-list", type=str, default="5,10,20,50")
    p.add_argument("--k3-list", type=str, default="10,20,50")
    p.add_argument("--k2-list", type=str, default="10,20,50")
    p.add_argument("--k1-list", type=str, default="10,20,50")

    p.add_argument(
        "--use-age-session-bins",
        action="store_true",
        help=(
            "Use (journey age bin, time-since-start bin) conditioned semi-Markov when the counts artifact includes it. "
            "Requires an 18-tuple artifact built with semimarkov3.py --use-age-session-bins."
        ),
    )
    p.add_argument(
        "--age-session-k",
        type=float,
        default=None,
        help="(Legacy) Convenience alias for setting both --age-k and --session-k to the same value.",
    )
    p.add_argument(
        "--age-k",
        type=float,
        default=None,
        help="Optional single interpolation strength for age-bin conditioning.",
    )
    p.add_argument(
        "--session-k",
        type=float,
        default=None,
        help="Optional single interpolation strength for session-age conditioning.",
    )
    p.add_argument(
        "--age-k-list",
        type=str,
        default="",
        help="Optional comma-separated list of age-bin interpolation strengths.",
    )
    p.add_argument(
        "--session-k-list",
        type=str,
        default="",
        help="Optional comma-separated list of session-age interpolation strengths.",
    )
    p.add_argument(
        "--age-session-k-list",
        type=str,
        default="50",
        help="(Legacy) Comma-separated list used for both age and session when the separate lists are omitted.",
    )
    p.add_argument("--age-bin-edges-events", type=str, default=",".join(str(x) for x in sm.AGE_BIN_EDGES_EVENTS_DEFAULT))
    p.add_argument(
        "--session-age-edges-seconds",
        type=str,
        default=",".join(str(x) for x in sm.SESSION_AGE_EDGES_SECONDS_DEFAULT),
    )

    p.add_argument("--balanced", action="store_true", help="Evaluate on a balanced (pos/neg) subset")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunksize", type=int, default=250_000)

    p.add_argument(
        "--output",
        type=str,
        default="outputs/tune_semimarkov3_results.csv",
        help="CSV path for grid-search results",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = sm._load_yaml_config(Path(args.config))
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}

    event_definitions_path = Path(str(data_cfg.get("event_definitions_path", "event_definitions.csv")))
    success_event = str(data_cfg.get("success_event", SUCCESS_EVENT))
    inactivity_days_for_unsuccessful = int(data_cfg.get("inactivity_days_for_unsuccessful", 60))

    cache_path = Path(str(args.counts_cache))
    if not cache_path.exists():
        if not str(args.train_logs).strip():
            raise FileNotFoundError(
                f"Counts artifact not found at {cache_path}. Run semimarkov3.py once or pass --train-logs to build it."
            )

        train_paths = [Path(p.strip()) for p in str(args.train_logs).split(",") if p.strip()]
        if not train_paths:
            raise ValueError("--train-logs was provided but empty")

        # Build vocab like semimarkov3
        event_defs = load_event_definitions(str(event_definitions_path))
        from preprocessing import build_vocab  # local import

        vocab = build_vocab(list(event_defs["event_name"].astype(str)) + [sm.INACTIVE_EVENT])

        cache_key = sm._make_counts_cache_key(
            event_log_paths=train_paths,
            event_definitions_path=event_definitions_path,
            success_event=success_event,
            inactivity_days_for_unsuccessful=inactivity_days_for_unsuccessful,
            chunksize=int(args.chunksize),
            timestamp_policy="warn",
            dedupe_policy="same_timestamp",
            use_age_session_bins=bool(args.use_age_session_bins),
            age_bin_edges_events=[int(x) for x in str(args.age_bin_edges_events).split(",") if str(x).strip()],
            session_age_edges_seconds=[
                int(x) for x in str(args.session_age_edges_seconds).split(",") if str(x).strip()
            ],
        )

        _ = sm._load_or_build_counts(
            cache_path=cache_path,
            use_cache=True,
            force_recount=True,
            cache_key=cache_key,
            build_kwargs={
                "event_log_paths": train_paths,
                "vocab": vocab,
                "success_event": success_event,
                "inactivity_days_for_unsuccessful": inactivity_days_for_unsuccessful,
                "chunksize": int(args.chunksize),
                "timestamp_policy": "warn",
                "dedupe_policy": "same_timestamp",
                "use_age_session_bins": bool(args.use_age_session_bins),
                "age_bin_edges_events": [int(x) for x in str(args.age_bin_edges_events).split(",") if str(x).strip()],
                "session_age_edges_seconds": [
                    int(x) for x in str(args.session_age_edges_seconds).split(",") if str(x).strip()
                ],
            },
        )

    counts = _load_counts_from_cache(cache_path)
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
            ongoing_contexts,
            ongoing_gap_bins,
            _global_latest,
        ) = counts
        trigram_gap_agesess_counts = {}
        trigram_gap_agesess_totals = Counter()
        ongoing_age_bins = {}
        ongoing_session_age_bins = {}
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
            ongoing_contexts,
            ongoing_gap_bins,
            ongoing_age_bins,
            ongoing_session_age_bins,
            _global_latest,
        ) = counts
    else:
        raise ValueError(
            f"Expected 14-tuple or 18-tuple counts artifact. Got len={len(counts)}. "
            "Rebuild the artifact with the current semimarkov3.py (use --recount)."
        )

    eval_log = Path(str(args.eval_log))
    if not eval_log.exists():
        raise FileNotFoundError(str(eval_log))

    # Rebuild vocab consistently (needed for candidate_event_ids and success/inactive ids).
    event_defs = load_event_definitions(str(event_definitions_path))
    from preprocessing import UNK_TOKEN, build_vocab  # local import

    vocab = build_vocab(list(event_defs["event_name"].astype(str)) + [sm.INACTIVE_EVENT])
    pad_id = int(vocab[sm.PAD_TOKEN])

    candidate_event_ids = sorted({int(v) for v in vocab.values() if int(v) != pad_id})

    success_name = canonicalize_event_name(str(success_event))
    success_id_raw = vocab.get(success_name)
    if success_id_raw is None:
        raise ValueError(f"success_event '{success_event}' not found in vocab")
    success_id = int(success_id_raw)
    inactive_id = int(vocab[sm.INACTIVE_EVENT])

    if not ongoing_contexts:
        raise ValueError("No ongoing journeys found in the artifact")

    ongoing_ids = sorted(list(set(ongoing_contexts.keys())))

    k_list = sorted(set(_parse_int_list(args.k_list)))
    if any(k < 0 for k in k_list):
        raise ValueError("k-list must be >= 0")
    max_k = int(max(k_list))

    labels = _iter_eval_labels(
        eval_log=eval_log,
        ongoing_ids=set(ongoing_ids),
        success_event=success_event,
        max_k=max_k,
        chunksize=int(args.chunksize),
    )

    eval_ids = ongoing_ids
    if bool(args.balanced):
        eval_ids = _balanced_subset(eval_ids, labels, seed=int(args.seed))

    y = np.asarray([int(labels.get(uid, 0)) for uid in eval_ids], dtype=np.int32)

    # Context state space (same as semimarkov3 main)
    context_ids = sorted({int(v) for v in vocab.values()})
    all_contexts = [(int(a), int(b), int(c)) for a, b, c in itertools.product(context_ids, repeat=3)]

    gap_k_list = sorted(set(_parse_float_list(args.gap_k_list)))
    k3_list = sorted(set(_parse_float_list(args.k3_list)))
    k2_list = sorted(set(_parse_float_list(args.k2_list)))
    k1_list = sorted(set(_parse_float_list(args.k1_list)))
    # Derive separate age/session hyperparameter grids.
    if getattr(args, "age_k", None) is not None:
        age_k_list = [float(getattr(args, "age_k"))]
    elif str(getattr(args, "age_k_list", "")).strip():
        age_k_list = sorted(set(_parse_float_list(args.age_k_list)))
    else:
        age_k_list = sorted(set(_parse_float_list(args.age_session_k_list)))

    if getattr(args, "session_k", None) is not None:
        session_k_list = [float(getattr(args, "session_k"))]
    elif str(getattr(args, "session_k_list", "")).strip():
        session_k_list = sorted(set(_parse_float_list(args.session_k_list)))
    else:
        session_k_list = sorted(set(_parse_float_list(args.age_session_k_list)))

    if getattr(args, "age_session_k", None) is not None:
        # Legacy override sets both unless separately specified.
        v = float(getattr(args, "age_session_k"))
        if getattr(args, "age_k", None) is None and (not str(getattr(args, "age_k_list", "")).strip()):
            age_k_list = [v]
        if getattr(args, "session_k", None) is None and (not str(getattr(args, "session_k_list", "")).strip()):
            session_k_list = [v]

    rows: List[Dict[str, Any]] = []

    for horizon_k, gap_k, k3, k2, k1, age_k, session_k in itertools.product(
        k_list, gap_k_list, k3_list, k2_list, k1_list, age_k_list, session_k_list
    ):
        # Set global backoff weights in semimarkov3 module
        sm.BACKOFF_K3 = float(k3)
        sm.BACKOFF_K2 = float(k2)
        sm.BACKOFF_K1 = float(k1)

        use_age_sess = bool(args.use_age_session_bins)
        if use_age_sess and (not trigram_gap_agesess_counts or not ongoing_age_bins or not ongoing_session_age_bins):
            raise ValueError(
                "--use-age-session-bins requires an 18-tuple counts artifact built with semimarkov3.py --use-age-session-bins"
            )

        p_pred = np.zeros((len(eval_ids),), dtype=np.float64)
        idx_of: Dict[str, int] = {uid: i for i, uid in enumerate(eval_ids)}

        if not use_age_sess:
            ctx_to_idx, p_mat = sm._compute_success_within_k_full_semimarkov(
                contexts=all_contexts,
                candidate_next_event_ids=candidate_event_ids,
                trigram_counts=trigram_counts,
                trigram_totals=trigram_totals,
                trigram_gap_counts=trigram_gap_counts,
                trigram_gap_totals=trigram_gap_totals,
                gap_trans_counts=gap_trans_counts,
                gap_trans_totals=gap_trans_totals,
                bigram_counts=bigram_counts,
                bigram_totals=bigram_totals,
                unigram_cond_counts=unigram_cond_counts,
                unigram_cond_totals=unigram_cond_totals,
                unigram_next=unigram_next,
                success_event_id=int(success_id),
                inactive_event_id=int(inactive_id),
                horizon_k=int(horizon_k),
                gap_k=float(gap_k),
                include_pad_gap_state=True,
            )

            for uid in eval_ids:
                ctx = ongoing_contexts[uid]
                gi = int(ongoing_gap_bins.get(uid, sm.GAP_BIN_PAD))
                ctxi = int(ctx_to_idx[ctx])
                if gi < 0 or gi >= int(p_mat.shape[1]):
                    gi = int(min(max(gi, 0), int(p_mat.shape[1]) - 1))
                p_pred[int(idx_of[uid])] = float(p_mat[ctxi, gi])
        else:
            groups: Dict[Tuple[int, int], List[str]] = {}
            for uid in eval_ids:
                a = int(ongoing_age_bins.get(uid, 0))
                s = int(ongoing_session_age_bins.get(uid, 0))
                groups.setdefault((a, s), []).append(uid)

            needed_age_bins = {int(a) for (a, _s) in groups.keys()}
            needed_session_bins = {int(s) for (_a, s) in groups.keys()}
            (
                age_counts_by_a,
                age_totals_by_a,
                sess_counts_by_s,
                sess_totals_by_s,
            ) = sm._build_marginal_gap_counts_from_agesess(
                trigram_gap_agesess_counts=trigram_gap_agesess_counts,
                trigram_gap_agesess_totals=trigram_gap_agesess_totals,
                needed_age_bins=needed_age_bins,
                needed_session_age_bins=needed_session_bins,
            )

            for (a, s), uids in groups.items():
                age_counts2 = age_counts_by_a.get(int(a), {})
                age_totals2 = age_totals_by_a.get(int(a), Counter())
                sess_counts2 = sess_counts_by_s.get(int(s), {})
                sess_totals2 = sess_totals_by_s.get(int(s), Counter())
                ctx_to_idx, p_mat = sm._compute_success_within_k_full_semimarkov(
                    contexts=all_contexts,
                    candidate_next_event_ids=candidate_event_ids,
                    trigram_counts=trigram_counts,
                    trigram_totals=trigram_totals,
                    trigram_gap_counts=trigram_gap_counts,
                    trigram_gap_totals=trigram_gap_totals,
                    trigram_gap_counts_age=age_counts2,
                    trigram_gap_totals_age=age_totals2,
                    age_k=float(age_k),
                    trigram_gap_counts_session=sess_counts2,
                    trigram_gap_totals_session=sess_totals2,
                    session_k=float(session_k),
                    gap_trans_counts=gap_trans_counts,
                    gap_trans_totals=gap_trans_totals,
                    bigram_counts=bigram_counts,
                    bigram_totals=bigram_totals,
                    unigram_cond_counts=unigram_cond_counts,
                    unigram_cond_totals=unigram_cond_totals,
                    unigram_next=unigram_next,
                    success_event_id=int(success_id),
                    inactive_event_id=int(inactive_id),
                    horizon_k=int(horizon_k),
                    gap_k=float(gap_k),
                    include_pad_gap_state=True,
                )

                for uid in uids:
                    ctx = ongoing_contexts[uid]
                    gi = int(ongoing_gap_bins.get(uid, sm.GAP_BIN_PAD))
                    ctxi = int(ctx_to_idx[ctx])
                    if gi < 0 or gi >= int(p_mat.shape[1]):
                        gi = int(min(max(gi, 0), int(p_mat.shape[1]) - 1))
                    p_pred[int(idx_of[uid])] = float(p_mat[ctxi, gi])

        ll = _log_loss(y.astype(np.float64), p_pred)
        br = _brier(y.astype(np.float64), p_pred)

        rows.append(
            {
                "horizon_k": int(horizon_k),
                "gap_k": float(gap_k),
                "use_age_session_bins": bool(args.use_age_session_bins),
                "age_k": float(age_k),
                "session_k": float(session_k),
                "backoff_k3": float(k3),
                "backoff_k2": float(k2),
                "backoff_k1": float(k1),
                "n_eval": int(len(eval_ids)),
                "pos_rate": float(y.mean()) if len(y) else float("nan"),
                "log_loss": float(ll),
                "brier": float(br),
            }
        )

        # Lightweight progress print
        print(
            f"k={horizon_k:>3} gap_k={gap_k:>6.1f} AK={age_k:>6.1f} SK={session_k:>6.1f} K3={k3:>6.1f} K2={k2:>6.1f} K1={k1:>6.1f} "
            f"| ll={ll:.6f} brier={br:.6f} n={len(eval_ids)}"
        )

    out = Path(str(args.output))
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df = df.sort_values(["log_loss", "brier"], ascending=[True, True], kind="mergesort")
    df.to_csv(out, index=False)

    best = df.iloc[0].to_dict() if not df.empty else {}
    print(f"\nWrote results to {out}")
    if best:
        print("Best (by log_loss then brier):")
        for k, v in best.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
