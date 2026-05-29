from __future__ import annotations

"""3rd-order Markov chain baseline for ongoing journeys.

This script builds a 3rd-order (trigram context) Markov chain over event sequences.

To reduce the overly-uniform bias that add-one (Laplace) smoothing introduces in
sparse high-order contexts, it uses an interpolated backoff smoother:

    P(e | a,b,c) = w3 * P_MLE(e|a,b,c)
                + w2 * P_MLE(e|b,c)
                + w1 * P_MLE(e|c)
                + w0 * P0(e)

Where weights are data-dependent and P0 is a (smoothed) global unigram next-event
distribution.

It then identifies *ongoing* journeys using the same logic as the rest of the
project (see preprocessing.build_journey_records) and predicts a finite-horizon
probability for each ongoing journey:

    P(hit success within the next k events)

Example:
    python markov3_predict.py --config configs/train_config.yaml

    python markov3_predict.py \
        --event-logs data/dat_train1.csv,data/dat_train2.csv \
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
Context2 = Tuple[int, int]


TimestampPolicy = str  # {'warn','skip','error'}
DedupePolicy = str  # {'none','same_timestamp','consecutive'}

INACTIVE_EVENT = "inactive"


# Interpolation strengths. Larger values put more weight on lower-order models
# unless the higher-order context has substantial counts.
BACKOFF_K3 = 20.0
BACKOFF_K2 = 50.0
BACKOFF_K1 = 50.0


def _smoothed_prob(count: int, total: int, vocab_size: int) -> float:
    total_i = int(total)
    vocab_i = int(vocab_size)
    if vocab_i <= 0:
        raise ValueError("vocab_size must be positive")
    return float((int(count) + 1) / (total_i + vocab_i))


def _lambda(total: int, k: float) -> float:
    t = float(int(total))
    if t <= 0.0:
        return 0.0
    return float(t / (t + float(k)))


def _interpolated_next_prob(
    *,
    ctx: Context3,
    next_event_id: int,
    candidate_next_event_ids: Sequence[int],
    trigram_counts: Dict[Context3, Counter[int]],
    trigram_totals: Counter[Context3],
    bigram_counts: Dict[Context2, Counter[int]],
    bigram_totals: Counter[Context2],
    unigram_cond_counts: Dict[int, Counter[int]],
    unigram_cond_totals: Counter[int],
    unigram_next: Counter[int],
) -> float:
    """Interpolated backoff probability P(next|ctx).

    Uses MLE conditionals at 3/2/1-gram levels and a smoothed global unigram P0.
    """
    next_id = int(next_event_id)
    b, c = int(ctx[1]), int(ctx[2])

    t3 = int(trigram_totals.get(ctx, 0))
    t2 = int(bigram_totals.get((b, c), 0))
    t1 = int(unigram_cond_totals.get(c, 0))

    l3 = _lambda(t3, BACKOFF_K3)
    l2 = _lambda(t2, BACKOFF_K2)
    l1 = _lambda(t1, BACKOFF_K1)

    w3 = l3
    w2 = (1.0 - l3) * l2
    w1 = (1.0 - l3) * (1.0 - l2) * l1
    w0 = (1.0 - l3) * (1.0 - l2) * (1.0 - l1)

    p3 = float(trigram_counts.get(ctx, {}).get(next_id, 0) / t3) if t3 > 0 else 0.0
    p2 = float(bigram_counts.get((b, c), {}).get(next_id, 0) / t2) if t2 > 0 else 0.0
    p1 = float(unigram_cond_counts.get(c, {}).get(next_id, 0) / t1) if t1 > 0 else 0.0

    # Global unigram backoff P0: smoothed to avoid zeros.
    vocab_size = int(len(candidate_next_event_ids))
    unigram_total = int(sum(unigram_next.values()))
    p0 = _smoothed_prob(int(unigram_next.get(next_id, 0)), unigram_total, vocab_size)

    return float(w3 * p3 + w2 * p2 + w1 * p1 + w0 * p0)


def _shift_context(ctx: Context3, next_event_id: int) -> Context3:
    return int(ctx[1]), int(ctx[2]), int(next_event_id)


def _compute_success_within_k(
    *,
    contexts: Sequence[Context3],
    candidate_next_event_ids: Sequence[int],
    trigram_counts: Dict[Context3, Counter[int]],
    trigram_totals: Counter[Context3],
    bigram_counts: Dict[Context2, Counter[int]],
    bigram_totals: Counter[Context2],
    unigram_cond_counts: Dict[int, Counter[int]],
    unigram_cond_totals: Counter[int],
    unigram_next: Counter[int],
    success_event_id: int,
    inactive_event_id: int,
    horizon_k: int,
) -> Dict[Context3, float]:
    """Compute P(hit success within next k events) for each context.

    Let p_t(ctx) = P(hit success within <=t steps starting from ctx). Then:

        p_0(ctx) = 1 if last(ctx)==success else 0
        p_t(ctx) = sum_e P(e|ctx) * p_{t-1}(shift(ctx,e))

    with absorbing boundary conditions applied each step:
        if last(ctx)==success: p_t(ctx)=1
        if last(ctx)==inactive: p_t(ctx)=0

    Transition probabilities use an interpolated backoff smoother (3/2/1-gram
    MLE + smoothed global unigram).
    """
    k = int(horizon_k)
    if k < 0:
        raise ValueError("horizon_k must be >= 0")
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

    # Trigram totals for weights
    totals3_arr = np.asarray([int(trigram_totals.get(ctx, 0)) for ctx in ctx_list], dtype=np.int32)

    # Build edge list for trigram expectation: sum(count_e * p[next_ctx_e]) / total
    src_edges: List[int] = []
    dst_edges: List[int] = []
    w_edges: List[int] = []
    for ctx, counter in trigram_counts.items():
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

    # Global unigram backoff distribution P0
    unigram_total = int(sum(unigram_next.values()))
    unigram_probs = np.asarray([
        _smoothed_prob(int(unigram_next.get(int(e), 0)), unigram_total, vocab_size)
        for e in candidate_next.tolist()
    ], dtype=np.float64)

    # Context-id indexing for bigram/unigram conditionals
    context_ids = sorted({int(x) for ctx in ctx_list for x in ctx})
    id_to_pos = {int(eid): i for i, eid in enumerate(context_ids)}
    n_ctx_ids = int(len(context_ids))
    n_bigrams = int(n_ctx_ids * n_ctx_ids)

    b_pos = np.asarray([int(id_to_pos[int(ctx[1])]) for ctx in ctx_list], dtype=np.int32)
    c_pos = np.asarray([int(id_to_pos[int(ctx[2])]) for ctx in ctx_list], dtype=np.int32)
    bigram_idx_for_state = (b_pos * n_ctx_ids + c_pos).astype(np.int32)

    # Bigram totals array
    totals2_arr = np.zeros((n_bigrams,), dtype=np.int32)
    for (b, c), t in bigram_totals.items():
        bi = int(id_to_pos.get(int(b), -1))
        ci = int(id_to_pos.get(int(c), -1))
        if bi < 0 or ci < 0:
            continue
        totals2_arr[int(bi * n_ctx_ids + ci)] = int(t)

    # Unigram-conditional totals array
    totals1_arr = np.zeros((n_ctx_ids,), dtype=np.int32)
    for c_id, t in unigram_cond_totals.items():
        pi = id_to_pos.get(int(c_id))
        if pi is None:
            continue
        totals1_arr[int(pi)] = int(t)

    # Unigram-conditional probability matrix P(e|c)
    probs1 = np.zeros((n_ctx_ids, vocab_size), dtype=np.float64)
    for c_id, counter in unigram_cond_counts.items():
        pi = id_to_pos.get(int(c_id))
        if pi is None:
            continue
        tot = int(unigram_cond_totals.get(int(c_id), 0))
        if tot <= 0:
            continue
        for j, e in enumerate(candidate_next.tolist()):
            cnt = int(counter.get(int(e), 0))
            if cnt:
                probs1[int(pi), int(j)] = float(cnt / tot)

    # Bigram edges for expectation under P(e|b,c)
    src2_edges: List[int] = []
    dst2_edges: List[int] = []
    w2_edges: List[int] = []
    for (b, c), counter in bigram_counts.items():
        bi = id_to_pos.get(int(b))
        ci = id_to_pos.get(int(c))
        if bi is None or ci is None:
            continue
        src2 = int(bi * n_ctx_ids + ci)
        tot2 = int(bigram_totals.get((int(b), int(c)), 0))
        if tot2 <= 0:
            continue
        for eid, cnt in counter.items():
            dst_ctx = (int(b), int(c), int(eid))
            dst = ctx_to_idx.get(dst_ctx)
            if dst is None:
                continue
            src2_edges.append(int(src2))
            dst2_edges.append(int(dst))
            w2_edges.append(int(cnt))

    if src2_edges:
        src2_edges_arr = np.asarray(src2_edges, dtype=np.int32)
        dst2_edges_arr = np.asarray(dst2_edges, dtype=np.int32)
        w2_edges_arr = np.asarray(w2_edges, dtype=np.float64)
    else:
        src2_edges_arr = np.zeros((0,), dtype=np.int32)
        dst2_edges_arr = np.zeros((0,), dtype=np.int32)
        w2_edges_arr = np.zeros((0,), dtype=np.float64)

    # Initialize p
    p = np.zeros((n_states,), dtype=np.float64)
    p[success_mask] = 1.0
    p[inactive_mask] = 0.0

    # Precompute interpolation weights per state
    l3 = np.where(totals3_arr > 0, totals3_arr.astype(np.float64) / (totals3_arr.astype(np.float64) + BACKOFF_K3), 0.0)
    t2_state = totals2_arr[bigram_idx_for_state].astype(np.float64)
    l2 = np.where(t2_state > 0, t2_state / (t2_state + BACKOFF_K2), 0.0)
    t1_state = totals1_arr[c_pos].astype(np.float64)
    l1 = np.where(t1_state > 0, t1_state / (t1_state + BACKOFF_K1), 0.0)

    w3 = l3
    w2 = (1.0 - l3) * l2
    w1 = (1.0 - l3) * (1.0 - l2) * l1
    w0 = (1.0 - l3) * (1.0 - l2) * (1.0 - l1)

    for _ in range(int(k)):
        p_next = p[next_idx]

        # exp0: expectation under global unigram P0
        exp0 = p_next @ unigram_probs

        # exp1: expectation under P(e|c)
        probs1_for_state = probs1[c_pos]
        exp1 = (p_next * probs1_for_state).sum(axis=1)

        # exp2: expectation under P(e|b,c)
        if src2_edges_arr.size > 0:
            weighted2 = w2_edges_arr * p[dst2_edges_arr]
            sum2 = np.bincount(src2_edges_arr, weights=weighted2, minlength=n_bigrams)
        else:
            sum2 = np.zeros((n_bigrams,), dtype=np.float64)
        exp2_bigram = np.zeros((n_bigrams,), dtype=np.float64)
        mask2 = totals2_arr > 0
        if bool(mask2.any()):
            exp2_bigram[mask2] = sum2[mask2] / totals2_arr[mask2].astype(np.float64)
        exp2 = exp2_bigram[bigram_idx_for_state]

        # exp3: expectation under P(e|a,b,c)
        if src_edges_arr.size > 0:
            weighted3 = w_edges_arr * p[dst_edges_arr]
            sum3 = np.bincount(src_edges_arr, weights=weighted3, minlength=n_states)
        else:
            sum3 = np.zeros((n_states,), dtype=np.float64)
        exp3 = np.zeros((n_states,), dtype=np.float64)
        mask3 = totals3_arr > 0
        if bool(mask3.any()):
            exp3[mask3] = sum3[mask3] / totals3_arr[mask3].astype(np.float64)

        new_p = w3 * exp3 + w2 * exp2 + w1 * exp1 + w0 * exp0

        # Enforce absorbing boundary conditions
        new_p[success_mask] = 1.0
        new_p[inactive_mask] = 0.0

        p = new_p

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

    This is important for large event logs.
    """
    try:
        header = pd.read_csv(path, nrows=0)
        usecols = _choose_usecols_from_header(list(header.columns))
        if usecols:
            return pd.read_csv(path, usecols=usecols, low_memory=False)
    except Exception as exc:
        LOGGER.warning("Could not infer usecols for %s (%s); falling back to full read.", path, exc)

    return pd.read_csv(path, low_memory=False)


def _iter_normalized_events(
    path: Path,
    *,
    chunksize: int,
) -> Iterable[Tuple[str, pd.Timestamp, str]]:
    """Yield normalized (user_id, event_time, event_name) rows from a CSV.

    Uses chunked reading to handle large logs.
    """
    header = pd.read_csv(path, nrows=0)
    usecols = _choose_usecols_from_header(list(header.columns))
    if not usecols:
        # Fall back to full read in chunks.
        usecols = None

    reader = pd.read_csv(path, usecols=usecols, chunksize=int(chunksize), low_memory=False)
    for chunk in reader:
        normalized = normalize_event_log_columns(chunk)
        if normalized.empty:
            continue

        normalized["event_time"] = pd.to_datetime(normalized["event_time"], errors="coerce")
        normalized = normalized.dropna(subset=["event_time", "user_id", "event_name"])
        if normalized.empty:
            continue

        # Ensure deterministic ordering within each chunk.
        normalized = normalized.sort_values(["user_id", "event_time"], kind="mergesort")

        for user_id, event_time, event_name in normalized[["user_id", "event_time", "event_name"]].itertuples(index=False):
            yield str(user_id), pd.Timestamp(event_time), str(event_name)


def _build_markov_counts_from_event_logs(
    *,
    event_log_paths: Sequence[Path],
    vocab: Dict[str, int],
    success_event: str,
    inactivity_days_for_unsuccessful: int,
    chunksize: int,
    timestamp_policy: TimestampPolicy = "warn",
    dedupe_policy: DedupePolicy = "same_timestamp",
) -> Tuple[
    Dict[Context3, Counter[int]],
    Counter[Context3],
    Dict[Context2, Counter[int]],
    Counter[Context2],
    Dict[int, Counter[int]],
    Counter[int],
    Counter[int],
    Dict[str, Context3],
    pd.Timestamp,
]:
    """Stream events across all logs, concatenating by id, and build Markov counts.

    Returns:
        trigram_counts, trigram_totals,
        bigram_counts, bigram_totals,
        unigram_cond_counts, unigram_cond_totals,
        unigram_next,
        ongoing_contexts_by_id, global_latest_timestamp
    """
    inactive_id = int(vocab[INACTIVE_EVENT])
    success_name = canonicalize_event_name(str(success_event))
    success_id_raw = vocab.get(success_name)
    if success_id_raw is None:
        raise ValueError(
            f"Configured success_event '{success_event}' is not present in vocab/event_definitions.csv after canonicalization ({success_name})."
        )
    success_id = int(success_id_raw)
    unk_id = int(vocab.get("<UNK>", 1))

    trigram_counts: DefaultDict[Context3, Counter[int]] = defaultdict(Counter)
    trigram_totals: Counter[Context3] = Counter()

    bigram_counts: DefaultDict[Context2, Counter[int]] = defaultdict(Counter)
    bigram_totals: Counter[Context2] = Counter()

    unigram_cond_counts: DefaultDict[int, Counter[int]] = defaultdict(Counter)
    unigram_cond_totals: Counter[int] = Counter()

    unigram_next: Counter[int] = Counter()

    last3_by_id: Dict[str, List[int]] = {}
    last_time_by_id: Dict[str, pd.Timestamp] = {}
    last_event_name_by_id: Dict[str, str] = {}
    last_event_time_by_id: Dict[str, pd.Timestamp] = {}
    terminated_success: set[str] = set()

    global_latest: pd.Timestamp | None = None
    time_order_violations = 0

    for path in event_log_paths:
        if not path.exists():
            raise FileNotFoundError(f"Event log not found: {path}")
        LOGGER.info("Streaming event log: %s", path)

        for user_id, event_time, event_name in _iter_normalized_events(path, chunksize=int(chunksize)):
            if user_id in terminated_success:
                continue

            if global_latest is None or event_time > global_latest:
                global_latest = event_time

            prev_time = last_time_by_id.get(user_id)
            if prev_time is not None and event_time < prev_time:
                time_order_violations += 1
                if str(timestamp_policy) == "error":
                    raise ValueError(
                        f"Within-id timestamp order violation for id={user_id}: {event_time} < {prev_time}"
                    )
                if str(timestamp_policy) == "skip":
                    continue

            # Canonicalize + map to ID.
            canonical = canonicalize_event_name(event_name)
            event_id = int(vocab.get(canonical, unk_id))

            # Optional duplicate removal.
            if str(dedupe_policy) != "none":
                prev_name = last_event_name_by_id.get(user_id)
                prev_evt_time = last_event_time_by_id.get(user_id)

                if str(dedupe_policy) == "same_timestamp":
                    if prev_name is not None and prev_evt_time is not None:
                        if canonical == prev_name and event_time == prev_evt_time:
                            continue
                elif str(dedupe_policy) == "consecutive":
                    if prev_name is not None and canonical == prev_name:
                        continue

            last3 = last3_by_id.get(user_id)
            if last3 is None:
                last3 = []

            if len(last3) == 3:
                ctx = (int(last3[0]), int(last3[1]), int(last3[2]))
                trigram_counts[ctx][event_id] += 1
                trigram_totals[ctx] += 1
                unigram_next[event_id] += 1

                b, c = int(last3[1]), int(last3[2])
                bigram_counts[(b, c)][event_id] += 1
                bigram_totals[(b, c)] += 1

                last1 = int(last3[2])
                unigram_cond_counts[last1][event_id] += 1
                unigram_cond_totals[last1] += 1

            last3.append(int(event_id))
            if len(last3) > 3:
                last3 = last3[-3:]

            last3_by_id[user_id] = last3
            # Track last seen time for inactivity. Never let it move backwards
            # unless we are in "warn" mode (historical behavior).
            if prev_time is None:
                last_time_by_id[user_id] = event_time
            else:
                if event_time >= prev_time:
                    last_time_by_id[user_id] = event_time
                else:
                    if str(timestamp_policy) == "warn":
                        last_time_by_id[user_id] = event_time
                    else:
                        last_time_by_id[user_id] = prev_time

            last_event_name_by_id[user_id] = canonical
            last_event_time_by_id[user_id] = event_time

            if event_id == success_id:
                terminated_success.add(user_id)

    if global_latest is None:
        raise ValueError("No valid events found across provided logs")

    if time_order_violations > 0:
        LOGGER.warning(
            "Observed %d within-id timestamp order violations while streaming. "
            "Markov counts assume per-id event order is chronological.",
            time_order_violations,
        )

    # Append 'inactive' terminal event to any non-success journey inactive >= threshold.
    ongoing_contexts: Dict[str, Context3] = {}
    for user_id, last_time in last_time_by_id.items():
        if user_id in terminated_success:
            continue

        inactive_days = int((global_latest - last_time).days)
        last3 = last3_by_id.get(user_id, [])
        ctx = _pad_context_left(last3, pad_id=int(vocab[PAD_TOKEN]))

        if inactive_days >= int(inactivity_days_for_unsuccessful):
            trigram_counts[ctx][inactive_id] += 1
            trigram_totals[ctx] += 1
            unigram_next[inactive_id] += 1

            b, c = int(ctx[1]), int(ctx[2])
            bigram_counts[(b, c)][inactive_id] += 1
            bigram_totals[(b, c)] += 1

            last1 = int(ctx[2])
            unigram_cond_counts[last1][inactive_id] += 1
            unigram_cond_totals[last1] += 1
        else:
            ongoing_contexts[user_id] = ctx

    return (
        trigram_counts,
        trigram_totals,
        bigram_counts,
        bigram_totals,
        unigram_cond_counts,
        unigram_cond_totals,
        unigram_next,
        ongoing_contexts,
        global_latest,
    )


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
            "If omitted, uses config.data.event_log_path and auto-adds data/dat_train2.csv (or data/dat_train1.csv) "
            "when present."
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
        "--chunksize",
        type=int,
        default=250_000,
        help="CSV chunk size for streaming large datasets.",
    )

    parser.add_argument(
        "--timestamp-policy",
        type=str,
        default="warn",
        choices=["warn", "skip", "error"],
        help=(
            "What to do if an id's event_timestamp goes backwards vs a previously seen row for that id. "
            "'warn' counts+logs only (default). 'skip' ignores the out-of-order row. 'error' raises immediately."
        ),
    )
    parser.add_argument(
        "--dedupe-policy",
        type=str,
        default="same_timestamp",
        choices=["none", "same_timestamp", "consecutive"],
        help=(
            "Optional duplicate-event removal while streaming. "
            "'same_timestamp' drops repeated (id,event_time,event_name) duplicates. "
            "'consecutive' drops repeated consecutive event_name for an id (regardless of timestamp)."
        ),
    )
    parser.add_argument(
        "--horizon-k",
        type=int,
        default=12,
        help="Compute P(success within next k events).",
    )
    parser.add_argument(
        "--absorption-max-iters",
        type=int,
        default=200,
        help="(Deprecated) Previously used for absorption. Ignored; use --horizon-k.",
    )
    parser.add_argument(
        "--absorption-tol",
        type=float,
        default=1e-8,
        help="(Deprecated) Previously used for absorption. Ignored; use --horizon-k.",
    )

    parser.add_argument(
        "--backoff-k3",
        type=float,
        default=BACKOFF_K3,
        help=(
            "Interpolation strength for trigram model weight. Larger => trust trigram less unless it has many counts."
        ),
    )
    parser.add_argument(
        "--backoff-k2",
        type=float,
        default=BACKOFF_K2,
        help=(
            "Interpolation strength for bigram model weight. Larger => trust bigram less unless it has many counts."
        ),
    )
    parser.add_argument(
        "--backoff-k1",
        type=float,
        default=BACKOFF_K1,
        help=(
            "Interpolation strength for unigram-conditional model weight. Larger => trust it less unless it has many counts."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = _load_yaml_config(Path(args.config))
    setup_logging(str(args.log_file))

    # Tune backoff aggressiveness from CLI.
    global BACKOFF_K3, BACKOFF_K2, BACKOFF_K1
    BACKOFF_K3 = float(args.backoff_k3)
    BACKOFF_K2 = float(args.backoff_k2)
    BACKOFF_K1 = float(args.backoff_k1)
    if BACKOFF_K3 <= 0.0 or BACKOFF_K2 <= 0.0 or BACKOFF_K1 <= 0.0:
        raise ValueError("Backoff K values must be > 0")
    LOGGER.info(
        "Backoff interpolation strengths: K3=%.3f K2=%.3f K1=%.3f",
        float(BACKOFF_K3),
        float(BACKOFF_K2),
        float(BACKOFF_K1),
    )

    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}

    # Decide which logs to use.
    if args.event_logs.strip():
        event_log_paths = [Path(p.strip()) for p in args.event_logs.split(",") if p.strip()]
    else:
        base = Path(str(data_cfg.get("event_log_path", "data/dat_train1.csv")))

        # If base points at dat_train1/dat_train2 and the other exists, concatenate
        # them in chronological order (train1 -> train2) so ongoing journeys in 1
        # can finish in 2.
        dt1 = Path("data/dat_train1.csv")
        dt2 = Path("data/dat_train2.csv")
        base_name = base.name.lower()
        if base_name in {"dat_train1.csv", "dat_train2.csv"} and dt1.exists() and dt2.exists():
            event_log_paths = [dt1, dt2]
        else:
            event_log_paths = [base]

    missing = [p for p in event_log_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing event log file(s): " + ", ".join(str(p) for p in missing)
        )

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

    # Candidate next events: all vocab IDs except PAD.
    candidate_event_ids = sorted({int(v) for v in vocab.values() if int(v) != pad_id})

    LOGGER.info(
        "Building Markov counts (streaming; interpolated backoff smoothing at inference)... "
        "timestamp_policy=%s dedupe_policy=%s",
        str(args.timestamp_policy),
        str(args.dedupe_policy),
    )
    (
        trigram_counts,
        trigram_totals,
        bigram_counts,
        bigram_totals,
        unigram_cond_counts,
        unigram_cond_totals,
        unigram_next,
        ongoing_contexts,
        global_latest,
    ) = _build_markov_counts_from_event_logs(
        event_log_paths=event_log_paths,
        vocab=vocab,
        success_event=success_event,
        inactivity_days_for_unsuccessful=inactivity_days_for_unsuccessful,
        chunksize=int(args.chunksize),
        timestamp_policy=str(args.timestamp_policy),
        dedupe_policy=str(args.dedupe_policy),
    )
    LOGGER.info(
        "Streaming complete: %d contexts with outgoing transitions; %d ongoing journeys; global_latest=%s",
        len(trigram_counts),
        len(ongoing_contexts),
        global_latest.isoformat(),
    )

    # Summaries used for optional next-event output.
    # Global best from unigram counts:
    unigram_total = int(sum(unigram_next.values()))
    vocab_size = len(candidate_event_ids)
    if unigram_total > 0:
        global_best_event, global_best_count = max(
            unigram_next.items(), key=lambda kv: (int(kv[1]), -int(kv[0]))
        )
        global_best = (int(global_best_event), _smoothed_prob(int(global_best_count), unigram_total, vocab_size))
    else:
        global_best = (int(candidate_event_ids[0]), 1.0 / float(vocab_size))

    # NOTE: best-next per context is computed on-demand for ongoing journeys
    # using the same interpolated backoff probability as the absorption solver.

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
    for ctx, counter in trigram_counts.items():
        total = int(trigram_totals.get(ctx, 0))
        if total <= 0:
            continue
        sum_probs = 0.0

        ctx_names = [id_to_name.get(int(x), id_to_name.get(unk_id, "<UNK>")) for x in ctx]
        for next_id, raw_count in counter.items():
            next_name = id_to_name.get(int(next_id), id_to_name.get(unk_id, "<UNK>"))
            prob = _interpolated_next_prob(
                ctx=ctx,
                next_event_id=int(next_id),
                candidate_next_event_ids=candidate_event_ids,
                trigram_counts=trigram_counts,
                trigram_totals=trigram_totals,
                bigram_counts=bigram_counts,
                bigram_totals=bigram_totals,
                unigram_cond_counts=unigram_cond_counts,
                unigram_cond_totals=unigram_cond_totals,
                unigram_next=unigram_next,
            )
            sum_probs += float(prob)
            transition_rows.append(
                {
                    "context_event_1": ctx_names[0],
                    "context_event_2": ctx_names[1],
                    "context_event_3": ctx_names[2],
                    "next_event": next_name,
                    "count": int(raw_count),
                    "context_total": int(total),
                    "probability": float(prob),
                    # Mass assigned to next events not listed (i.e., not observed
                    # after this ctx at 3-gram level).
                    "unseen_probability_mass": 0.0,
                }
            )

        unseen_mass = float(max(0.0, min(1.0, 1.0 - sum_probs)))
        if counter:
            # Update unseen mass for all rows of this context.
            for i in range(len(transition_rows) - len(counter), len(transition_rows)):
                transition_rows[i]["unseen_probability_mass"] = unseen_mass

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
        raise ValueError("'order_shipped' must exist in vocab to compute success-within-k probability")
    ship_id_int = int(ship_id)
    inactive_id_int = int(vocab[INACTIVE_EVENT])

    # Compute success-within-k probabilities for contexts.
    context_ids = sorted({int(v) for v in vocab.values()})
    all_contexts: List[Context3] = [(int(a), int(b), int(c)) for a, b, c in product(context_ids, repeat=3)]
    LOGGER.info(
        "Computing success-within-k probabilities over %d contexts (k=%d; terminal inactive supported)...",
        len(all_contexts),
        int(args.horizon_k),
    )
    within_k_p = _compute_success_within_k(
        contexts=all_contexts,
        candidate_next_event_ids=candidate_event_ids,
        trigram_counts=trigram_counts,
        trigram_totals=trigram_totals,
        bigram_counts=bigram_counts,
        bigram_totals=bigram_totals,
        unigram_cond_counts=unigram_cond_counts,
        unigram_cond_totals=unigram_cond_totals,
        unigram_next=unigram_next,
        success_event_id=ship_id_int,
        inactive_event_id=inactive_id_int,
        horizon_k=int(args.horizon_k),
    )

    ongoing_rows: List[Dict[str, Any]] = []
    for user_id, ctx in ongoing_contexts.items():
        ship_prob = float(within_k_p.get(ctx, 0.0))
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
        for user_id, ctx in ongoing_contexts.items():
            # Compute best-next by scanning candidate next events under the same
            # interpolated smoother.
            best_id = int(global_event_id)
            best_p = float(0.0)
            for cand in candidate_event_ids:
                p_cand = _interpolated_next_prob(
                    ctx=ctx,
                    next_event_id=int(cand),
                    candidate_next_event_ids=candidate_event_ids,
                    trigram_counts=trigram_counts,
                    trigram_totals=trigram_totals,
                    bigram_counts=bigram_counts,
                    bigram_totals=bigram_totals,
                    unigram_cond_counts=unigram_cond_counts,
                    unigram_cond_totals=unigram_cond_totals,
                    unigram_next=unigram_next,
                )
                if p_cand > best_p:
                    best_p = float(p_cand)
                    best_id = int(cand)

            pred_event_id, pred_prob = int(best_id), float(best_p)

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
