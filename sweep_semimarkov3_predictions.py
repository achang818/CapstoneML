from __future__ import annotations

"""Generate multiple semi-Markov prediction CSVs from a cached counts artifact.

This script is for external evaluation workflows (e.g., Kaggle): instead of
computing labels and optimizing a metric locally, it emits a batch of
`ongoing_predictions`-shaped files for a small set of hyperparameter settings.

It loads the counting artifact produced by semimarkov3.py (joblib cache) and
re-runs only the DP solver for each hyperparameter combination.

Typical usage (manual narrowing / "binary search")
--------------------------------------------------
Start with a coarse sweep of 3-7 values of one knob (e.g. gap-k), keeping the
others fixed. Pick the best submission, then sweep a narrower neighborhood.

Example
-------
python sweep_semimarkov3_predictions.py \
  --counts-cache artifacts/semimarkov_counts.joblib \
  --config configs/train_config.yaml \
  --output-dir outputs/sweeps/semimarkov3 \
  --k-list 12 \
  --gap-k-list 5,20,100 \
    --age-session-k-list 20,50,100 \
  --k3-list 20 --k2-list 50 --k1-list 50
"""

import argparse
import itertools
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
    p = argparse.ArgumentParser(description="Emit many semimarkov3 prediction files from a cached counts artifact")
    p.add_argument("--config", type=str, default="configs/train_config.yaml")
    p.add_argument(
        "--counts-cache",
        type=str,
        default="artifacts/semimarkov_counts.joblib",
        help="Path to semimarkov3 counts artifact (joblib).",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/semimarkov3_sweep",
        help="Directory to write prediction CSVs + a manifest.",
    )
    p.add_argument(
        "--name-prefix",
        type=str,
        default="semimarkov3",
        help="Prefix for output file names.",
    )

    p.add_argument("--k-list", type=str, default="12")
    p.add_argument("--gap-k-list", type=str, default="100")
    p.add_argument("--k3-list", type=str, default="50")
    p.add_argument("--k2-list", type=str, default="100")
    p.add_argument("--k1-list", type=str, default="100")

    p.add_argument(
        "--no-semi-markov",
        action="store_true",
        help="Run the plain Markov solver (context-only) instead of full semi-Markov.",
    )

    p.add_argument(
        "--use-age-session-bins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use (journey age bin, time-since-start bin) conditioned semi-Markov when the counts artifact includes it. "
            "Requires an 18-tuple artifact built with semimarkov3.py --use-age-session-bins."
        ),
    )
    p.add_argument(
        "--age-k",
        type=float,
        default=100,
        help="Optional single interpolation strength for age-bin conditioning.",
    )
    p.add_argument(
        "--session-k",
        type=float,
        default=100,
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

    return p.parse_args()


def main() -> None:
    args = parse_args()

    cache_path = Path(str(args.counts_cache))
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Counts artifact not found at {cache_path}. Run semimarkov3.py once to create it."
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

    if not ongoing_contexts:
        raise ValueError("No ongoing journeys found in the artifact")

    cfg = sm._load_yaml_config(Path(args.config))
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}

    event_definitions_path = Path(str(data_cfg.get("event_definitions_path", "event_definitions.csv")))
    success_event = str(data_cfg.get("success_event", SUCCESS_EVENT))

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

    # Context state space (same as semimarkov3 main)
    context_ids = sorted({int(v) for v in vocab.values()})
    all_contexts = [(int(a), int(b), int(c)) for a, b, c in itertools.product(context_ids, repeat=3)]

    k_list = sorted(set(_parse_int_list(args.k_list)))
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

    out_dir = Path(str(args.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = sorted(list(ongoing_contexts.keys()))

    manifest_rows: List[Dict[str, Any]] = []

    for horizon_k, gap_k, k3, k2, k1, age_k, session_k in itertools.product(
        k_list, gap_k_list, k3_list, k2_list, k1_list, age_k_list, session_k_list
    ):
        # Set global backoff weights in semimarkov3 module
        sm.BACKOFF_K3 = float(k3)
        sm.BACKOFF_K2 = float(k2)
        sm.BACKOFF_K1 = float(k1)

        # Solve
        if bool(args.no_semi_markov):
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
                horizon_k=int(horizon_k),
            )
            preds = [float(p_ctx.get(ongoing_contexts[uid], 0.0)) for uid in ids]
        else:
            use_age_sess = bool(args.use_age_session_bins)
            if use_age_sess and (not trigram_gap_agesess_counts or not ongoing_age_bins or not ongoing_session_age_bins):
                raise ValueError(
                    "--use-age-session-bins requires an 18-tuple counts artifact built with semimarkov3.py --use-age-session-bins"
                )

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

                preds = []
                for uid in ids:
                    ctx = ongoing_contexts[uid]
                    gi = int(ongoing_gap_bins.get(uid, sm.GAP_BIN_PAD))
                    ctxi = int(ctx_to_idx[ctx])
                    if gi < 0 or gi >= int(p_mat.shape[1]):
                        gi = int(min(max(gi, 0), int(p_mat.shape[1]) - 1))
                    preds.append(float(p_mat[ctxi, gi]))
            else:
                # Group journeys by (age_bin, session_age_bin), solve per group.
                preds_by_id: Dict[str, float] = {}
                groups: Dict[Tuple[int, int], List[str]] = {}
                for uid in ids:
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
                        preds_by_id[uid] = float(p_mat[ctxi, gi])

                preds = [float(preds_by_id.get(uid, 0.0)) for uid in ids]

        # Write predictions
        mode = "plain" if bool(args.no_semi_markov) else "semimarkov"
        use_age_sess_for_run = (mode == "semimarkov") and bool(args.use_age_session_bins)
        suffix = f"k{int(horizon_k)}_gapk{float(gap_k):g}_K3{float(k3):g}_K2{float(k2):g}_K1{float(k1):g}"
        if use_age_sess_for_run:
            suffix = f"{suffix}_AK{float(age_k):g}_SK{float(session_k):g}"
        fname = f"{str(args.name_prefix)}_{mode}_{suffix}.csv"
        out_path = out_dir / fname

        pd.DataFrame({"id": ids, "order_shipped": preds}, columns=["id", "order_shipped"]).to_csv(out_path, index=False)

        manifest_rows.append(
            {
                "mode": mode,
                "horizon_k": int(horizon_k),
                "gap_k": float(gap_k),
                "use_age_session_bins": bool(args.use_age_session_bins),
                "age_k": float(age_k),
                "session_k": float(session_k),
                "backoff_k3": float(k3),
                "backoff_k2": float(k2),
                "backoff_k1": float(k1),
                "file": str(out_path),
            }
        )

        print(f"Wrote {out_path}")

    manifest_path = out_dir / f"{str(args.name_prefix)}_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    print(f"\nWrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
