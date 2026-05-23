from __future__ import annotations

"""Naive 3rd-order Markov chain next-event predictor for ongoing journeys.

This script builds a 3rd-order (trigram context) Markov chain over event sequences.
Transition probabilities use add-one (Laplace) smoothing to avoid zero probabilities:

    P(next=e | ctx) = (count(ctx, e) + 1) / (total(ctx) + |V|)

Where |V| is the number of candidate next events.

It then identifies *ongoing* journeys using the same logic as the rest of the
project (see preprocessing.build_journey_records) and predicts the most likely
next event for each ongoing journey based on its last 3 observed events.

Example:
    python markov3_predict.py --config configs/train_config.yaml

    python markov3_predict.py \
        --event-logs data/dat_train1.csv,data/open_journeys2.csv \
        --output outputs/ongoing_markov3_next_event.csv

Output CSV columns:
    - id
    - context_event_1, context_event_2, context_event_3
    - predicted_next_event
    - predicted_next_event_probability
"""

import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path
from itertools import product
from typing import Any, DefaultDict, Dict, Iterable, List, Sequence, Tuple

import pandas as pd
import yaml
import numpy as np

from pipeline_logging import setup_logging
from preprocessing import (
    PAD_TOKEN,
    SUCCESS_EVENT,
    canonicalize_event_name,
    load_event_definitions,
    normalize_event_log_columns,
)


LOGGER = logging.getLogger(__name__)


Context3 = Tuple[int, int, int]

INACTIVE_EVENT = "inactive"


def _smoothed_prob(count: int, total: int, vocab_size: int) -> float:
    total_i = int(total)
    vocab_i = int(vocab_size)
    if vocab_i <= 0:
        raise ValueError("vocab_size must be positive")
    return float((int(count) + 1) / (total_i + vocab_i))


def _shift_context(ctx: Context3, next_event_id: int) -> Context3:
    return int(ctx[1]), int(ctx[2]), int(next_event_id)


def _compute_absorption_probabilities(
    *,
    contexts: Sequence[Context3],
    candidate_next_event_ids: Sequence[int],
    transition_counts: Dict[Context3, Counter[int]],
    totals: Counter[Context3],
    unigram_next: Counter[int],
    success_event_id: int,
    inactive_event_id: int,
    tol: float = 1e-10,
    max_iters: int = 500,
) -> Dict[Context3, float]:
    """Solve for P(eventually hit success before inactive) for each context.

    This uses fixed-point iteration over:
        p(ctx) = sum_e P(e|ctx) * p(shift(ctx,e))

    with absorbing boundary conditions:
        if last(ctx) == success: p(ctx)=1
        if last(ctx) == inactive: p(ctx)=0

    For unseen contexts (no outgoing counts), it backs off to a smoothed unigram
    distribution over next events.
    """
    candidate_next = np.asarray([int(e) for e in candidate_next_event_ids], dtype=np.int32)
    vocab_size = int(candidate_next.shape[0])
    if vocab_size <= 0:
        raise ValueError("candidate_next_event_ids is empty")

    # Index contexts
    ctx_list = [(int(a), int(b), int(c)) for (a, b, c) in contexts]
    ctx_to_idx = {ctx: i for i, ctx in enumerate(ctx_list)}
    n_states = int(len(ctx_list))

    # Next-index table: (state, next_event) -> next_state
    next_idx = np.empty((n_states, vocab_size), dtype=np.int32)
    for i, ctx in enumerate(ctx_list):
        b, c = int(ctx[1]), int(ctx[2])
        for j, eid in enumerate(candidate_next.tolist()):
            nxt = (b, c, int(eid))
            next_idx[i, j] = int(ctx_to_idx[nxt])

    # Terminal masks
    last_ids = np.asarray([int(ctx[2]) for ctx in ctx_list], dtype=np.int32)
    success_mask = last_ids == int(success_event_id)
    inactive_mask = last_ids == int(inactive_event_id)

    # Totals/denoms for Laplace smoothing
    totals_arr = np.asarray([int(totals.get(ctx, 0)) for ctx in ctx_list], dtype=np.int32)
    denom_arr = totals_arr.astype(np.float64) + float(vocab_size)
    base_arr = 1.0 / denom_arr
    inv_denom_arr = 1.0 / denom_arr

    # Build edge list for count-weight term: sum(count_e * p[next_ctx_e]) / denom
    src_edges: List[int] = []
    dst_edges: List[int] = []
    w_edges: List[int] = []
    for ctx, counter in transition_counts.items():
        src = ctx_to_idx.get((int(ctx[0]), int(ctx[1]), int(ctx[2])))
        if src is None:
            continue
        for eid, cnt in counter.items():
            src_edges.append(int(src))
            dst_edges.append(int(ctx_to_idx[_shift_context((int(ctx[0]), int(ctx[1]), int(ctx[2])), int(eid))]))
            w_edges.append(int(cnt))

    if src_edges:
        src_edges_arr = np.asarray(src_edges, dtype=np.int32)
        dst_edges_arr = np.asarray(dst_edges, dtype=np.int32)
        w_edges_arr = np.asarray(w_edges, dtype=np.float64)
    else:
        src_edges_arr = np.zeros((0,), dtype=np.int32)
        dst_edges_arr = np.zeros((0,), dtype=np.int32)
        w_edges_arr = np.zeros((0,), dtype=np.float64)

    # Unigram backoff distribution for unseen contexts
    unigram_total = int(sum(unigram_next.values()))
    unigram_probs = np.asarray(
        [_smoothed_prob(int(unigram_next.get(int(e), 0)), unigram_total, vocab_size) for e in candidate_next.tolist()],
        dtype=np.float64,
    )

    # Initialize p
    p = np.zeros((n_states,), dtype=np.float64)
    p[success_mask] = 1.0
    p[inactive_mask] = 0.0

    for _ in range(int(max_iters)):
        # sum_all[i] = sum_j p[next_idx[i,j]]
        sum_all = p[next_idx].sum(axis=1)

        # count-weight term per src: sum(count_e * p[dst])
        if src_edges_arr.size > 0:
            weighted = w_edges_arr * p[dst_edges_arr]
            sum_counts = np.bincount(src_edges_arr, weights=weighted, minlength=n_states)
        else:
            sum_counts = np.zeros((n_states,), dtype=np.float64)

        new_p = base_arr * sum_all + inv_denom_arr * sum_counts

        # Backoff for unseen contexts (no outgoing counts)
        unseen_mask = totals_arr == 0
        if bool(unseen_mask.any()):
            # new_p = sum_j unigram_probs[j] * p[next_idx[i,j]]
            new_p_unseen = (p[next_idx] * unigram_probs.reshape(1, -1)).sum(axis=1)
            new_p[unseen_mask] = new_p_unseen[unseen_mask]

        # Enforce absorbing boundary conditions
        new_p[success_mask] = 1.0
        new_p[inactive_mask] = 0.0

        delta = float(np.max(np.abs(new_p - p)))
        p = new_p
        if delta <= float(tol):
            break

    return {ctx: float(p[i]) for i, ctx in enumerate(ctx_list)}


def _load_yaml_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} must parse to a dict.")
    return cfg


def _choose_usecols_from_header(columns: Sequence[str]) -> List[str]:
    """Pick a minimal column set that still lets normalize_event_log_columns work."""
    candidates = [
        # user id candidates
        "user_id",
        "id",
        "journey_id",
        "customer_id",
        "account_id",
        # time candidates
        "event_time",
        "event_timestamp",
        "timestamp",
        "ts",
        # event name candidates
        "event_name",
        "event",
        "event_type",
        "name",
    ]

    lookup = {str(c).strip().lower(): str(c) for c in columns}
    chosen: List[str] = []
    for cand in candidates:
        actual = lookup.get(cand)
        if actual is not None and actual not in chosen:
            chosen.append(actual)

    # normalize_event_log_columns has a special case for customer_id + account_id
    # (composite ids), so if one is present and the other is too, keep both.
    customer = lookup.get("customer_id")
    account = lookup.get("account_id")
    if customer is not None and account is not None:
        if customer not in chosen:
            chosen.append(customer)
        if account not in chosen:
            chosen.append(account)

    return chosen


def _read_event_log_minimal(path: Path) -> pd.DataFrame:
    """Read an event log CSV, attempting to load only relevant columns.

    This is important for large files like open_journeys2.csv.
    """
    try:
        header = pd.read_csv(path, nrows=0)
        usecols = _choose_usecols_from_header(list(header.columns))
        if usecols:
            return pd.read_csv(path, usecols=usecols, low_memory=False)
    except Exception as exc:
        LOGGER.warning("Could not infer usecols for %s (%s); falling back to full read.", path, exc)

    return pd.read_csv(path, low_memory=False)


def load_and_normalize_event_logs(event_log_paths: Sequence[Path]) -> pd.DataFrame:
    dfs: List[pd.DataFrame] = []
    for path in event_log_paths:
        if not path.exists():
            raise FileNotFoundError(f"Event log not found: {path}")
        LOGGER.info("Loading event log: %s", path)
        raw = _read_event_log_minimal(path)
        normalized = normalize_event_log_columns(raw)
        dfs.append(normalized)

    if not dfs:
        raise ValueError("No event logs were provided.")

    combined = pd.concat(dfs, ignore_index=True)
    return combined


def _label_and_build_sequences_per_dataset(
    *,
    events_df: pd.DataFrame,
    vocab: Dict[str, int],
    success_event: str,
    inactivity_days_for_unsuccessful: int,
) -> Tuple[List[List[int]], List[Tuple[Any, List[int]]]]:
    """Label journeys using the *dataset's* own max timestamp and build sequences.

    Returns:
        all_sequences: sequences for training the Markov model (includes terminal inactive token)
        ongoing: list of (user_id, event_ids) for journeys classified as ongoing
    """
    required = {"user_id", "event_time", "event_name"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = events_df.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce")
    if df["event_time"].isna().any():
        raise ValueError("Some event_time values are invalid. Use ISO datetime strings.")

    df = df.sort_values(["user_id", "event_time"])
    latest_timestamp = df["event_time"].max()
    grouped = df.groupby("user_id", sort=False)
    journeys = grouped.agg({"event_name": list, "event_time": list})
    journeys = journeys.rename(columns={"event_name": "event_names", "event_time": "event_times"})
    journeys["last_event_time"] = grouped["event_time"].max()

    from preprocessing import UNK_TOKEN

    unk_id = int(vocab.get(UNK_TOKEN, 1))
    inactive_id = int(vocab[INACTIVE_EVENT])
    success_name = str(success_event)

    all_sequences: List[List[int]] = []
    ongoing: List[Tuple[Any, List[int]]] = []

    for user_id, row in journeys.iterrows():
        event_names = row["event_names"]
        event_times = row["event_times"]
        last_event_time = row["last_event_time"]
        if not isinstance(event_names, list) or not isinstance(event_times, list) or len(event_names) == 0:
            continue

        # Canonicalize names to match vocab.
        names = [canonicalize_event_name(str(n)) for n in event_names]
        ids = [int(vocab.get(n, unk_id)) for n in names]

        # If success occurs, truncate at first success (treat as terminal).
        if success_name in names:
            first_idx = int(names.index(success_name))
            seq = ids[: first_idx + 1]
            all_sequences.append(seq)
            continue

        inactive_days = int((latest_timestamp - last_event_time).days)
        if inactive_days >= int(inactivity_days_for_unsuccessful):
            # Append terminal inactive state.
            seq = list(ids)
            seq.append(inactive_id)
            all_sequences.append(seq)
            continue

        # Ongoing
        all_sequences.append(list(ids))
        ongoing.append((user_id, list(ids)))

    return all_sequences, ongoing


def _pad_context_left(ids: Sequence[int], *, pad_id: int) -> Context3:
    last = list(ids[-3:])
    if len(last) < 3:
        last = [pad_id] * (3 - len(last)) + last
    return int(last[0]), int(last[1]), int(last[2])


def train_markov3(
    sequences: Iterable[Sequence[int]],
    *,
    candidate_event_ids: Sequence[int],

) -> Tuple[
    Dict[Context3, Counter[int]],
    Counter[Context3],
    Counter[int],
    Dict[Context3, Tuple[int, float]],
    Tuple[int, float],
]:
    """Train a trigram Markov model with counts and best-next summaries.

    Returns:
        transition_counts: ctx -> Counter(next_event_id -> count)
        totals: Counter(ctx -> total outgoing transitions)
        unigram_next: Counter(next_event_id -> count)
        best_for_context: ctx -> (best_next_event_id, p_smoothed(best|ctx))
        global_best: (best_next_event_id, p_smoothed(best)) used for unseen contexts
    """
    transition_counts: DefaultDict[Context3, Counter[int]] = defaultdict(Counter)
    totals: Counter[Context3] = Counter()
    unigram_next: Counter[int] = Counter()

    for seq in sequences:
        if seq is None:
            continue
        ids = [int(x) for x in seq]
        if len(ids) < 4:
            continue
        for i in range(len(ids) - 3):
            ctx = (ids[i], ids[i + 1], ids[i + 2])
            nxt = ids[i + 3]
            transition_counts[ctx][nxt] += 1
            totals[ctx] += 1
            unigram_next[nxt] += 1

    candidates = [int(e) for e in candidate_event_ids]
    vocab_size = len(candidates)
    if vocab_size <= 0:
        raise ValueError("candidate_event_ids is empty; cannot build a Markov model")

    unigram_total = int(sum(unigram_next.values()))
    if unigram_total == 0:
        global_best_event = candidates[0]
        global_best_prob = 1.0 / float(vocab_size)
    else:
        global_best_event, global_best_count = max(
            unigram_next.items(), key=lambda kv: (int(kv[1]), -int(kv[0]))
        )
        global_best_event = int(global_best_event)
        global_best_prob = _smoothed_prob(int(global_best_count), unigram_total, vocab_size)

    best_for_context: Dict[Context3, Tuple[int, float]] = {}
    for ctx, counter in transition_counts.items():
        total = int(totals[ctx])
        if total <= 0:
            continue
        best_event, best_count = max(counter.items(), key=lambda kv: (int(kv[1]), -int(kv[0])))
        best_event = int(best_event)
        best_count = int(best_count)
        prob = _smoothed_prob(best_count, total, vocab_size)
        best_for_context[(int(ctx[0]), int(ctx[1]), int(ctx[2]))] = (best_event, prob)

    return transition_counts, totals, unigram_next, best_for_context, (global_best_event, global_best_prob)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict next event for ongoing journeys using a 3rd-order Markov chain."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to YAML config (used for defaults like event_definitions_path).",
    )
    parser.add_argument(
        "--event-logs",
        type=str,
        default="",
        help=(
            "Comma-separated list of event log CSVs to learn from. "
            "If omitted, uses config.data.event_log_path and auto-adds data/open_journeys2.csv if present."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/ongoing_predictions_markov3.csv",
        help="Output CSV path for ongoing predictions (shape: id,order_shipped).",
    )
    parser.add_argument(
        "--transitions-output",
        type=str,
        default="outputs/markov3_transitions.csv",
        help="Output CSV path for Markov transition probabilities.",
    )
    parser.add_argument(
        "--next-event-output",
        type=str,
        default="",
        help=(
            "Optional output CSV path for detailed next-event predictions (includes context + top-1 next event). "
            "Leave empty to skip."
        ),
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default="logs/markov3_predict.log",
        help="Log file path.",
    )
    parser.add_argument(
        "--absorption-max-iters",
        type=int,
        default=200,
        help="Max iterations for absorption probability fixed-point solve.",
    )
    parser.add_argument(
        "--absorption-tol",
        type=float,
        default=1e-8,
        help="Convergence tolerance for absorption probability fixed-point solve.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = _load_yaml_config(Path(args.config))
    setup_logging(str(args.log_file))

    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}

    # Decide which logs to use.
    if args.event_logs.strip():
        event_log_paths = [Path(p.strip()) for p in args.event_logs.split(",") if p.strip()]
    else:
        base = Path(str(data_cfg.get("event_log_path", "data/dat_train1.csv")))
        event_log_paths = [base]
        extra = Path("data/open_journeys2.csv")
        if extra.exists() and extra.resolve() != base.resolve():
            event_log_paths.append(extra)

    event_definitions_path = Path(str(data_cfg.get("event_definitions_path", "event_definitions.csv")))
    success_event = str(data_cfg.get("success_event", SUCCESS_EVENT))
    inactivity_days_for_unsuccessful = int(data_cfg.get("inactivity_days_for_unsuccessful", 60))

    LOGGER.info("Loading event definitions: %s", event_definitions_path)
    event_defs = load_event_definitions(str(event_definitions_path))
    if "event_name" not in event_defs.columns:
        raise ValueError("event_definitions.csv must contain an 'event_name' column")

    # Build vocab exactly like preprocessing.prepare_from_event_log does, plus an 'inactive' terminal event.
    from preprocessing import UNK_TOKEN, build_vocab  # local import to avoid cycles

    vocab = build_vocab(list(event_defs["event_name"].astype(str)) + [INACTIVE_EVENT])
    pad_id = int(vocab[PAD_TOKEN])
    unk_id = int(vocab[UNK_TOKEN])

    LOGGER.info("Loading + normalizing %d event log(s)...", len(event_log_paths))
    events_df = load_and_normalize_event_logs(event_log_paths)

    # Label journeys per dataset (per-file max timestamp), and append an 'inactive' terminal event.
    sequences: List[List[int]] = []
    ongoing_user_sequences: List[Tuple[str, List[int]]] = []

    LOGGER.info("Labelling journeys per dataset and identifying ongoing records...")
    for path in event_log_paths:
        raw = _read_event_log_minimal(path)
        df_one = normalize_event_log_columns(raw)
        seqs, ongoing_pairs = _label_and_build_sequences_per_dataset(
            events_df=df_one,
            vocab=vocab,
            success_event=success_event,
            inactivity_days_for_unsuccessful=inactivity_days_for_unsuccessful,
        )
        sequences.extend(seqs)
        for uid, ids in ongoing_pairs:
            ongoing_user_sequences.append((str(uid), ids))

    LOGGER.info(
        "Prepared %d total journey sequences; %d are ongoing (across all datasets).",
        len(sequences),
        len(ongoing_user_sequences),
    )

    # Candidate next events: all vocab IDs except PAD.
    candidate_event_ids = sorted({int(v) for v in vocab.values() if int(v) != pad_id})

    LOGGER.info("Training 3rd-order Markov model (add-one smoothing)...")
    transition_counts, totals, unigram_next, best_for_ctx, global_best = train_markov3(
        sequences, candidate_event_ids=candidate_event_ids
    )

    # Build a stable id->name mapping that prefers canonical (no-parentheses) names.
    id_to_name: Dict[int, str] = {pad_id: PAD_TOKEN, unk_id: UNK_TOKEN, int(vocab[INACTIVE_EVENT]): INACTIVE_EVENT}
    for raw_name in event_defs["event_name"].astype(str).tolist():
        canonical = canonicalize_event_name(raw_name)
        event_id = vocab.get(canonical)
        if event_id is None:
            continue
        id_to_name[int(event_id)] = canonical

    global_event_id, global_prob = global_best
    global_event_name = id_to_name.get(int(global_event_id), "<UNKNOWN_EVENT_ID>")
    LOGGER.info(
        "Global fallback best-next event: %s (id=%d, p=%.6f)",
        global_event_name,
        int(global_event_id),
        float(global_prob),
    )

    # -------------------- Write transition probabilities --------------------

    transitions_output = Path(args.transitions_output)
    transitions_output.parent.mkdir(parents=True, exist_ok=True)
    vocab_size = len(candidate_event_ids)

    transition_rows: List[Dict[str, Any]] = []
    for ctx, counter in transition_counts.items():
        total = int(totals.get(ctx, 0))
        if total <= 0:
            continue
        distinct_next = int(len(counter))
        unseen_mass = float((vocab_size - distinct_next) / (total + vocab_size))

        ctx_names = [id_to_name.get(int(x), id_to_name.get(unk_id, "<UNK>")) for x in ctx]
        for next_id, raw_count in counter.items():
            next_name = id_to_name.get(int(next_id), id_to_name.get(unk_id, "<UNK>"))
            prob = _smoothed_prob(int(raw_count), total, vocab_size)
            transition_rows.append(
                {
                    "context_event_1": ctx_names[0],
                    "context_event_2": ctx_names[1],
                    "context_event_3": ctx_names[2],
                    "next_event": next_name,
                    "count": int(raw_count),
                    "context_total": int(total),
                    "probability": float(prob),
                    "unseen_probability_mass": float(unseen_mass),
                }
            )

    pd.DataFrame(
        transition_rows,
        columns=[
            "context_event_1",
            "context_event_2",
            "context_event_3",
            "next_event",
            "count",
            "context_total",
            "probability",
            "unseen_probability_mass",
        ],
    ).to_csv(transitions_output, index=False)
    LOGGER.info(
        "Wrote Markov transition probabilities to %s (%d rows)",
        transitions_output,
        len(transition_rows),
    )

    # -------------------- Write ongoing_predictions-shaped CSV --------------------

    ship_id = vocab.get("order_shipped")
    if ship_id is None:
        raise ValueError("'order_shipped' must exist in vocab to compute absorption probability")
    ship_id_int = int(ship_id)
    inactive_id_int = int(vocab[INACTIVE_EVENT])

    # Compute absorption probabilities for contexts.
    context_ids = sorted({int(v) for v in vocab.values()})
    all_contexts: List[Context3] = [(int(a), int(b), int(c)) for a, b, c in product(context_ids, repeat=3)]
    LOGGER.info(
        "Computing absorption probabilities over %d contexts (success vs inactive)...",
        len(all_contexts),
    )
    absorption_p = _compute_absorption_probabilities(
        contexts=all_contexts,
        candidate_next_event_ids=candidate_event_ids,
        transition_counts=transition_counts,
        totals=totals,
        unigram_next=unigram_next,
        success_event_id=ship_id_int,
        inactive_event_id=inactive_id_int,
        max_iters=int(args.absorption_max_iters),
        tol=float(args.absorption_tol),
    )

    ongoing_rows: List[Dict[str, Any]] = []
    for user_id, event_ids in ongoing_user_sequences:
        ctx = _pad_context_left(event_ids, pad_id=pad_id)
        ship_prob = float(absorption_p.get(ctx, 0.0))
        ongoing_rows.append({"id": str(user_id), "order_shipped": ship_prob})

    ongoing_output = Path(args.output)
    ongoing_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ongoing_rows, columns=["id", "order_shipped"]).to_csv(ongoing_output, index=False)
    LOGGER.info(
        "Wrote ongoing predictions (Markov) to %s (%d rows)",
        ongoing_output,
        len(ongoing_rows),
    )

    # -------------------- Optional: detailed next-event output --------------------

    if args.next_event_output.strip():
        rows: List[Dict[str, Any]] = []
        for user_id, event_ids in ongoing_user_sequences:
            ctx = _pad_context_left(event_ids, pad_id=pad_id)
            pred_event_id, pred_prob = best_for_ctx.get(ctx, global_best)

            ctx_names = [id_to_name.get(int(x), id_to_name.get(unk_id, "<UNK>")) for x in ctx]
            pred_name = id_to_name.get(int(pred_event_id), id_to_name.get(unk_id, "<UNK>"))

            rows.append(
                {
                    "id": str(user_id),
                    "context_event_1": ctx_names[0],
                    "context_event_2": ctx_names[1],
                    "context_event_3": ctx_names[2],
                    "predicted_next_event": pred_name,
                    "predicted_next_event_probability": float(pred_prob),
                }
            )

        next_event_output = Path(args.next_event_output)
        next_event_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            rows,
            columns=[
                "id",
                "context_event_1",
                "context_event_2",
                "context_event_3",
                "predicted_next_event",
                "predicted_next_event_probability",
            ],
        ).to_csv(next_event_output, index=False)
        LOGGER.info(
            "Wrote detailed next-event predictions to %s (%d rows)",
            next_event_output,
            len(rows),
        )


if __name__ == "__main__":
    main()
