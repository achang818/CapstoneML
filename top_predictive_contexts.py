from __future__ import annotations

"""Print the most predictive Markov-3 contexts for success vs failure.

This uses cached count artifacts (joblib) produced by semimarkov3.py / markov3_predict.py,
so it does NOT need to rescan the raw multi-GB event logs.

What it prints
--------------
Top-K contexts that are most predictive of:
  - success: highest P(success within K | context[, gap_bin])
  - failure: lowest  P(success within K | context[, gap_bin])

By default, it uses the semi-Markov DP (context + gap_bin) when the artifact
contains gap counts, matching your "3rd order with lots of bins" setup.

Example
-------
python top_predictive_contexts.py \
  --counts-cache artifacts/semimarkov_counts.joblib \
  --config configs/train_config.yaml \
  --horizon-k 12 \
  --min-support 200
"""

import argparse
import logging
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml

import semimarkov3 as sm
from preprocessing import SUCCESS_EVENT, canonicalize_event_name, load_event_definitions, build_vocab


LOGGER = logging.getLogger(__name__)


def _load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(str(path))
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg if isinstance(cfg, dict) else {}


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


def _build_id_to_name(vocab: Dict[str, int], event_defs: pd.DataFrame) -> Dict[int, str]:
    id_to_name: Dict[int, str] = {}
    for raw_name in event_defs["event_name"].astype(str).tolist():
        canonical = canonicalize_event_name(raw_name)
        eid = vocab.get(canonical)
        if eid is None:
            continue
        id_to_name[int(eid)] = canonical

    # Ensure inactive exists
    if sm.INACTIVE_EVENT in vocab:
        id_to_name[int(vocab[sm.INACTIVE_EVENT])] = sm.INACTIVE_EVENT

    # Pad/UNK names (if present)
    if sm.PAD_TOKEN in vocab:
        id_to_name[int(vocab[sm.PAD_TOKEN])] = sm.PAD_TOKEN
    if "<UNK>" in vocab:
        id_to_name[int(vocab["<UNK>"])] = "<UNK>"

    return id_to_name


def _format_ctx(ctx: Tuple[int, int, int], id_to_name: Dict[int, str]) -> Tuple[str, str, str]:
    return (
        str(id_to_name.get(int(ctx[0]), str(int(ctx[0])))),
        str(id_to_name.get(int(ctx[1]), str(int(ctx[1])))),
        str(id_to_name.get(int(ctx[2]), str(int(ctx[2])))),
    )


def _print_rows(title: str, rows: Sequence[Dict[str, Any]], *, top_k: int) -> None:
    print("\n" + title)
    print("-" * len(title))
    cols = ["rank", "p_success", "support", "ctx1", "ctx2", "ctx3", "gap_bin"]
    print(f"{cols[0]:>4}  {cols[1]:>9}  {cols[2]:>8}  {cols[3]:<28} {cols[4]:<28} {cols[5]:<28} {cols[6]:>7}")

    for i, r in enumerate(rows[: int(top_k)], start=1):
        print(
            f"{i:>4}  {float(r['p_success']):>9.4f}  {int(r['support']):>8}  "
            f"{str(r['ctx1'])[:28]:<28} {str(r['ctx2'])[:28]:<28} {str(r['ctx3'])[:28]:<28} {int(r['gap_bin']):>7}"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Print top predictive Markov-3 contexts for success/failure")
    ap.add_argument("--config", type=str, default="configs/train_config.yaml")
    ap.add_argument("--counts-cache", type=str, default="artifacts/semimarkov_counts.joblib")

    ap.add_argument("--horizon-k", type=int, default=12)
    ap.add_argument("--gap-k", type=float, default=100.0)
    ap.add_argument("--age-k", type=float, default=50.0)
    ap.add_argument("--session-k", type=float, default=50.0)

    ap.add_argument(
        "--use-age-session-bins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If artifact includes age/session conditioned counts, use them when available.",
    )

    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument(
        "--min-support",
        type=int,
        default=200,
        help="Minimum support (observed transitions out of (ctx,gap_bin)) to consider a context.",
    )
    ap.add_argument(
        "--gap-bins",
        type=str,
        default="",
        help=(
            "Optional comma-separated list of gap_bin values to include (e.g. '0,1,2'). "
            "Leave empty to include all bins."
        ),
    )
    ap.add_argument(
        "--exclude-gap-bins",
        type=str,
        default="",
        help="Optional comma-separated list of gap_bin values to exclude (e.g. '8').",
    )
    ap.add_argument(
        "--output-csv",
        type=str,
        default="outputs/top_predictive_contexts.csv",
        help="Write the full ranked table to CSV (empty disables).",
    )
    return ap.parse_args()


def _parse_int_csv(s: str) -> set[int]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    out: set[int] = set()
    for p in parts:
        try:
            out.add(int(p))
        except Exception:
            continue
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    cfg = _load_yaml_config(Path(str(args.config)))
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}

    event_defs = load_event_definitions(str(data_cfg.get("event_definitions_path", "event_definitions.csv")))
    vocab = build_vocab(list(event_defs["event_name"].astype(str)) + [sm.INACTIVE_EVENT])
    id_to_name = _build_id_to_name(vocab, event_defs)

    pad_id = int(vocab[sm.PAD_TOKEN])
    candidate_event_ids = sorted({int(v) for v in vocab.values() if int(v) != pad_id})

    success_event = canonicalize_event_name(str(data_cfg.get("success_event", SUCCESS_EVENT)))
    success_id_raw = vocab.get(success_event)
    if success_id_raw is None:
        raise ValueError(f"success_event '{success_event}' not found in vocab")
    success_id = int(success_id_raw)
    inactive_id = int(vocab[sm.INACTIVE_EVENT])

    counts_cache = Path(str(args.counts_cache))
    if not counts_cache.exists():
        raise FileNotFoundError(str(counts_cache))

    counts, _cache_key = _load_counts_from_cache(counts_cache)

    # Unpack supported cache formats.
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

    # Build full context state space (small here: ~34^3 ~ 39k)
    context_ids = sorted({int(v) for v in vocab.values()})
    all_contexts: List[sm.Context3] = [(int(a), int(b), int(c)) for a, b, c in product(context_ids, repeat=3)]

    use_semimarkov = bool(trigram_gap_counts) and bool(gap_trans_totals)

    include_gap_bins = _parse_int_csv(str(args.gap_bins)) if str(args.gap_bins).strip() else set()
    exclude_gap_bins = _parse_int_csv(str(args.exclude_gap_bins)) if str(args.exclude_gap_bins).strip() else set()

    if use_semimarkov:
        # Optional: if age/session counts exist but we don't have a specific bin, skip conditioning.
        # (Conditioning is mainly for per-journey inference; for global ranking, unconditioned is simplest.)
        ctx_to_idx, p_mat = sm._compute_success_within_k_full_semimarkov(
            contexts=all_contexts,
            candidate_next_event_ids=candidate_event_ids,
            trigram_counts=trigram_counts,
            trigram_totals=trigram_totals,
            trigram_gap_counts=trigram_gap_counts,
            trigram_gap_totals=trigram_gap_totals,
            trigram_gap_counts_age=None,
            trigram_gap_totals_age=None,
            age_k=float(args.age_k),
            trigram_gap_counts_session=None,
            trigram_gap_totals_session=None,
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

        nb = int(sm.N_GAP_BINS)
        n_gap_states = int(p_mat.shape[1])

        rows: List[Dict[str, Any]] = []
        min_support = int(args.min_support)

        # Iterate only contexts/gaps with observed support to keep results meaningful.
        for (ctx, g), tot in trigram_gap_totals.items():
            support = int(tot)
            if support < min_support:
                continue
            ctx3 = (int(ctx[0]), int(ctx[1]), int(ctx[2]))
            if int(ctx3[2]) in (int(success_id), int(inactive_id)):
                continue
            ctx_idx = ctx_to_idx.get(ctx3)
            if ctx_idx is None:
                continue
            gi = int(g)
            if include_gap_bins and gi not in include_gap_bins:
                continue
            if exclude_gap_bins and gi in exclude_gap_bins:
                continue
            if gi < 0 or gi >= n_gap_states:
                continue
            p_success = float(p_mat[int(ctx_idx), int(gi)])
            c1, c2, c3 = _format_ctx(ctx3, id_to_name)
            rows.append(
                {
                    "ctx1": c1,
                    "ctx2": c2,
                    "ctx3": c3,
                    "gap_bin": int(gi),
                    "support": int(support),
                    "p_success": float(p_success),
                }
            )

        if not rows:
            raise ValueError(
                "No contexts met the support filter. Try lowering --min-support or verify the counts cache."
            )

        df_out = pd.DataFrame(rows)
        df_out = df_out.sort_values(["p_success", "support"], ascending=[False, False]).reset_index(drop=True)

        top_success = df_out.head(int(args.top_k)).to_dict(orient="records")
        top_failure = (
            df_out.sort_values(["p_success", "support"], ascending=[True, False])
            .head(int(args.top_k))
            .to_dict(orient="records")
        )

        print(
            f"Mode: semimarkov (ctx+gap). Ranked {len(df_out)} contexts with support>={int(args.min_support)}. "
            f"gap states={n_gap_states} (real bins={nb}, +pad={n_gap_states-nb}). horizon_k={int(args.horizon_k)}"
        )
        _print_rows("Top predictive contexts for SUCCESS", top_success, top_k=int(args.top_k))
        _print_rows("Top predictive contexts for FAILURE", top_failure, top_k=int(args.top_k))

    else:
        # Fallback: markov only (no gap bins)
        p_ctx = sm._compute_success_within_k(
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
            inactive_event_id=int(inactive_id),
            horizon_k=int(args.horizon_k),
        )

        rows = []
        min_support = int(args.min_support)
        for ctx, tot in trigram_totals.items():
            support = int(tot)
            if support < min_support:
                continue
            ctx3 = (int(ctx[0]), int(ctx[1]), int(ctx[2]))
            if int(ctx3[2]) in (int(success_id), int(inactive_id)):
                continue
            p_success = float(p_ctx.get(ctx3, 0.0))
            c1, c2, c3 = _format_ctx(ctx3, id_to_name)
            rows.append(
                {
                    "ctx1": c1,
                    "ctx2": c2,
                    "ctx3": c3,
                    "gap_bin": -1,
                    "support": int(support),
                    "p_success": float(p_success),
                }
            )

        df_out = pd.DataFrame(rows)
        df_out = df_out.sort_values(["p_success", "support"], ascending=[False, False]).reset_index(drop=True)
        top_success = df_out.head(int(args.top_k)).to_dict(orient="records")
        top_failure = (
            df_out.sort_values(["p_success", "support"], ascending=[True, False])
            .head(int(args.top_k))
            .to_dict(orient="records")
        )

        print(
            f"Mode: markov (ctx only). Ranked {len(df_out)} contexts with support>={int(args.min_support)}. "
            f"horizon_k={int(args.horizon_k)}"
        )
        _print_rows("Top predictive contexts for SUCCESS", top_success, top_k=int(args.top_k))
        _print_rows("Top predictive contexts for FAILURE", top_failure, top_k=int(args.top_k))

    out_csv = str(args.output_csv).strip()
    if out_csv:
        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_path, index=False)
        print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
