from __future__ import annotations

"""Hyperparameter tuning for markov3_predict.

Goal
----
Pick hyperparameters empirically (instead of guessing) by training on one log and
validating on a later log.

This script:
  1) Trains Markov counts on --train-log
  2) Finds ids that are *ongoing* at the end of train
  3) Uses --eval-log as a continuation and labels each ongoing id by whether the
     success event occurs within the next K events in eval
  4) Grid-searches horizon-k and backoff Ks and reports Brier + log-loss

Notes
-----
- For the cleanest results, run on sorted logs (see sort_event_log.py). If logs
  are unsorted within-id, use --timestamp-policy skip (or sort first).
- The metric uses step-count (events), not elapsed time.

Example
-------
python tune_markov3.py \
  --train-log data/dat_train1.csv \
  --eval-log data/dat_train2.csv \
  --k-list 5,10,20 \
  --k3-list 10,20,50 \
  --k2-list 10,20,50 \
  --k1-list 10,20,50 \
  --timestamp-policy skip \
  --dedupe-policy same_timestamp
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

import markov3_predict as m3
from preprocessing import SUCCESS_EVENT, load_event_definitions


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
    d = (p.astype(np.float64) - y.astype(np.float64))
    return float((d * d).mean())


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tune markov3 hyperparameters via a train/eval split.")
    ap.add_argument("--config", default="configs/train_config.yaml")
    ap.add_argument("--train-log", required=True)
    ap.add_argument("--eval-log", required=True)
    ap.add_argument("--k-list", default="5,10,20")
    ap.add_argument("--k3-list", default="20")
    ap.add_argument("--k2-list", default="20")
    ap.add_argument("--k1-list", default="20")
    ap.add_argument("--chunksize", type=int, default=250_000)
    ap.add_argument("--timestamp-policy", choices=["warn", "skip", "error"], default="warn")
    ap.add_argument("--dedupe-policy", choices=["none", "same_timestamp", "consecutive"], default="none")
    ap.add_argument(
        "--balanced",
        action="store_true",
        help=(
            "Evaluate on a balanced subset of ongoing journeys: equal positives/negatives, "
            "where positive means success occurs within max(k-list) events in eval."
        ),
    )
    ap.add_argument(
        "--balanced-per-class",
        type=int,
        default=10_000,
        help="When --balanced is set, sample up to this many positives and this many negatives.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for subset sampling (used only when --balanced is set).",
    )
    ap.add_argument(
        "--output",
        default="outputs/markov3_tuning_results.csv",
        help="Write grid results as a CSV.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    train_log = Path(args.train_log)
    eval_log = Path(args.eval_log)
    if not train_log.exists():
        raise FileNotFoundError(str(train_log))
    if not eval_log.exists():
        raise FileNotFoundError(str(eval_log))

    cfg = m3._load_yaml_config(Path(args.config))
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}

    event_definitions_path = Path(str(data_cfg.get("event_definitions_path", "event_definitions.csv")))
    success_event = str(data_cfg.get("success_event", SUCCESS_EVENT))
    inactivity_days_for_unsuccessful = int(data_cfg.get("inactivity_days_for_unsuccessful", 60))

    event_defs = load_event_definitions(str(event_definitions_path))
    if "event_name" not in event_defs.columns:
        raise ValueError("event_definitions.csv must contain an 'event_name' column")

    from preprocessing import UNK_TOKEN, build_vocab  # local import

    vocab = build_vocab(list(event_defs["event_name"].astype(str)) + [m3.INACTIVE_EVENT])
    pad_id = int(vocab[m3.PAD_TOKEN])

    candidate_event_ids = sorted({int(v) for v in vocab.values() if int(v) != pad_id})

    (
        trigram_counts,
        trigram_totals,
        _,
        _,
        bigram_counts,
        bigram_totals,
        unigram_cond_counts,
        unigram_cond_totals,
        unigram_next,
        ongoing_contexts,
        _,
        _,
    ) = m3._build_markov_counts_from_event_logs(
        event_log_paths=[train_log],
        vocab=vocab,
        success_event=success_event,
        inactivity_days_for_unsuccessful=inactivity_days_for_unsuccessful,
        chunksize=int(args.chunksize),
        timestamp_policy=str(args.timestamp_policy),
        dedupe_policy=str(args.dedupe_policy),
    )

    if not ongoing_contexts:
        raise ValueError("No ongoing journeys found at end of train log; nothing to tune.")

    ongoing_ids = set(ongoing_contexts.keys())

    # Label each ongoing id by the step index of success in eval, if any, up to max_k.
    k_list = sorted(set(_parse_int_list(args.k_list)))
    if not k_list:
        raise ValueError("k-list is empty")
    if any(k < 0 for k in k_list):
        raise ValueError("k-list must be >= 0")

    max_k = int(max(k_list))

    # Build success event id
    success_name = m3.canonicalize_event_name(str(success_event))
    success_id_raw = vocab.get(success_name)
    if success_id_raw is None:
        raise ValueError(f"success_event {success_event} not found in vocab")
    success_id = int(success_id_raw)

    # Iterate eval events and record first success step for each ongoing id.
    steps_seen: Dict[str, int] = {uid: 0 for uid in ongoing_ids}
    success_step: Dict[str, int] = {}

    for user_id, event_time, event_name in m3._iter_normalized_events(eval_log, chunksize=int(args.chunksize)):
        if user_id not in ongoing_ids:
            continue
        if user_id in success_step:
            continue
        s = steps_seen.get(user_id, 0)
        if s >= max_k:
            continue

        canonical = m3.canonicalize_event_name(event_name)
        eid = int(vocab.get(canonical, int(vocab.get(UNK_TOKEN, 1))))
        s += 1
        steps_seen[user_id] = s
        if eid == success_id:
            success_step[user_id] = s

    # Optionally choose a balanced subset of ongoing ids.
    ids_all = sorted(ongoing_contexts.keys())
    if args.balanced:
        rng = np.random.default_rng(int(args.seed))
        positives = [uid for uid in ids_all if (success_step.get(uid, math.inf) <= max_k)]
        negatives = [uid for uid in ids_all if (success_step.get(uid, math.inf) > max_k)]

        if not positives or not negatives:
            raise ValueError(
                f"Cannot balance subset: positives={len(positives)} negatives={len(negatives)} under max_k={max_k}."
            )

        n = int(min(len(positives), len(negatives), int(args.balanced_per_class)))
        pos_sel = rng.choice(np.asarray(positives, dtype=object), size=n, replace=False)
        neg_sel = rng.choice(np.asarray(negatives, dtype=object), size=n, replace=False)
        ids_sorted = sorted([str(x) for x in np.concatenate([pos_sel, neg_sel])])
        print(
            f"Balanced subset enabled: using {n} positives + {n} negatives = {2*n} ongoing ids (max_k={max_k})."
        )
    else:
        ids_sorted = ids_all

    ctxs = [ongoing_contexts[i] for i in ids_sorted]

    # All contexts list for DP
    context_ids = sorted({int(v) for v in vocab.values()})
    all_contexts: List[m3.Context3] = [
        (int(a), int(b), int(c)) for a in context_ids for b in context_ids for c in context_ids
    ]

    k3_list = _parse_float_list(args.k3_list)
    k2_list = _parse_float_list(args.k2_list)
    k1_list = _parse_float_list(args.k1_list)

    rows: List[Dict[str, float]] = []

    for k3 in k3_list:
        for k2 in k2_list:
            for k1 in k1_list:
                # Set globals used by m3
                m3.BACKOFF_K3 = float(k3)
                m3.BACKOFF_K2 = float(k2)
                m3.BACKOFF_K1 = float(k1)

                for k in k_list:
                    within_k = m3._compute_success_within_k(
                        contexts=all_contexts,
                        candidate_next_event_ids=candidate_event_ids,
                        trigram_counts=trigram_counts,
                        trigram_totals=trigram_totals,
                        bigram_counts=bigram_counts,
                        bigram_totals=bigram_totals,
                        unigram_cond_counts=unigram_cond_counts,
                        unigram_cond_totals=unigram_cond_totals,
                        unigram_next=unigram_next,
                        success_event_id=int(success_id),
                        inactive_event_id=int(vocab[m3.INACTIVE_EVENT]),
                        horizon_k=int(k),
                    )

                    p = np.asarray([float(within_k.get(ctx, 0.0)) for ctx in ctxs], dtype=np.float64)
                    y = np.asarray(
                        [1.0 if (success_step.get(uid, math.inf) <= int(k)) else 0.0 for uid in ids_sorted],
                        dtype=np.float64,
                    )

                    rows.append(
                        {
                            "horizon_k": float(k),
                            "backoff_k3": float(k3),
                            "backoff_k2": float(k2),
                            "backoff_k1": float(k1),
                            "n_eval": float(len(y)),
                            "pos_rate": float(y.mean()),
                            "brier": float(_brier(y, p)),
                            "log_loss": float(_log_loss(y, p)),
                            "p_mean": float(p.mean()),
                            "p_max": float(p.max(initial=0.0)),
                        }
                    )

    out = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    best = out.sort_values(["log_loss", "brier"], ascending=True).head(10)
    print("Top 10 by log_loss then brier:")
    print(best.to_string(index=False))
    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
