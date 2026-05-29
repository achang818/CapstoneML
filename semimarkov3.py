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
import joblib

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
GapBin = int


TimestampPolicy = str  # {'warn','skip','error'}
DedupePolicy = str  # {'none','same_timestamp','consecutive'}

INACTIVE_EVENT = "inactive"

# Semi-Markov time-gap bins (between the last two observed events).
# Coarser 8-edge scheme for right-tailed gaps:
#   0-5m, 5m-1h, 1-6h, 6-24h, 1-3d, 3-7d, 7-14d, 14-60d, 60+d
GAP_BIN_EDGES_SECONDS: List[int] = [
    5 * 60,        # 0-5 min
    60 * 60,       # 5 min - 1 hr
    6 * 60 * 60,   # 1-6 hr
    24 * 60 * 60,  # 6-24 hr
    3 * 24 * 60 * 60,   # 1-3 day
    7 * 24 * 60 * 60,   # 3-7 days
    14 * 24 * 60 * 60,  # 7-14 days
    60 * 24 * 60 * 60,  # 14-60 days
]
N_GAP_BINS = len(GAP_BIN_EDGES_SECONDS) + 1
GAP_BIN_PAD: GapBin = N_GAP_BINS


# Additional (cheap) conditioning bins.
# - age_bin: number of events observed so far in the journey (right-tailed)
# - session_age_bin: time since journey start (right-tailed)
AGE_BIN_EDGES_EVENTS_DEFAULT: List[int] = [3, 6, 12, 24]
SESSION_AGE_EDGES_SECONDS_DEFAULT: List[int] = [
    6 * 60 * 60,        # 0-6 hr
    24 * 60 * 60,       # 6-24 hr
    7 * 24 * 60 * 60,   # 1-7 day
    60 * 24 * 60 * 60,  # 7-60 day
    180 * 24 * 60 * 60, # 60-180 day
]


def _bin_by_edges_int(value: int, edges: Sequence[int]) -> int:
    v = int(value)
    for i, edge in enumerate(edges):
        if v <= int(edge):
            return int(i)
    return int(len(edges))


def _bin_by_edges_float(value: float, edges: Sequence[int]) -> int:
    v = float(value)
    if not np.isfinite(v) or v < 0.0:
        v = 0.0
    for i, edge in enumerate(edges):
        if v <= float(int(edge)):
            return int(i)
    return int(len(edges))


def _set_gap_bins(edges_seconds: Sequence[int]) -> None:
    """Configure global semi-Markov gap bins.

    edges_seconds are the upper edges (seconds) for bins 0..len(edges)-1.
    Anything above the last edge maps to the final real bin (index len(edges)).
    """
    edges = [int(x) for x in edges_seconds]
    if not edges:
        raise ValueError("edges_seconds must be non-empty")
    if any(e <= 0 for e in edges):
        raise ValueError("gap-bin edges must be positive seconds")
    if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
        raise ValueError("gap-bin edges must be strictly increasing")

    global GAP_BIN_EDGES_SECONDS, N_GAP_BINS, GAP_BIN_PAD
    GAP_BIN_EDGES_SECONDS = edges
    N_GAP_BINS = len(GAP_BIN_EDGES_SECONDS) + 1
    GAP_BIN_PAD = int(N_GAP_BINS)


def _gap_to_bin(delta_seconds: float) -> GapBin:
    """Map a non-negative inter-event delta (seconds) to a discrete bin."""
    ds = float(delta_seconds)
    if not np.isfinite(ds) or ds < 0:
        ds = 0.0
    for i, edge in enumerate(GAP_BIN_EDGES_SECONDS):
        if ds <= float(edge):
            return int(i)
    return int(len(GAP_BIN_EDGES_SECONDS))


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


def _compute_first_step_with_gap(
    *,
    ctx: Context3,
    gap_bin: GapBin,
    candidate_next_event_ids: Sequence[int],
    trigram_gap_counts: Dict[Tuple[Context3, GapBin], Counter[int]],
    trigram_gap_totals: Counter[Tuple[Context3, GapBin]],
    gap_k: float,
    # base model pieces (backoff without gap)
    trigram_counts: Dict[Context3, Counter[int]],
    trigram_totals: Counter[Context3],
    bigram_counts: Dict[Context2, Counter[int]],
    bigram_totals: Counter[Context2],
    unigram_cond_counts: Dict[int, Counter[int]],
    unigram_cond_totals: Counter[int],
    unigram_next: Counter[int],
) -> np.ndarray:
    """Return a vector p_next[e] = P(next=e | ctx, gap_bin) over candidate_next_event_ids.

    Uses a simple interpolation:
        P(e|ctx,g) = lam_g * P_MLE(e|ctx,g) + (1-lam_g) * P(e|ctx)
    where lam_g = total(ctx,g)/(total(ctx,g)+gap_k).
    """
    g = int(gap_bin)
    key = (ctx, g)
    tot_g = int(trigram_gap_totals.get(key, 0))
    lam_g = float(tot_g / (tot_g + float(gap_k))) if tot_g > 0 else 0.0

    base_probs = np.asarray(
        [
            _interpolated_next_prob(
                ctx=ctx,
                next_event_id=int(e),
                candidate_next_event_ids=candidate_next_event_ids,
                trigram_counts=trigram_counts,
                trigram_totals=trigram_totals,
                bigram_counts=bigram_counts,
                bigram_totals=bigram_totals,
                unigram_cond_counts=unigram_cond_counts,
                unigram_cond_totals=unigram_cond_totals,
                unigram_next=unigram_next,
            )
            for e in candidate_next_event_ids
        ],
        dtype=np.float64,
    )

    if tot_g <= 0:
        return base_probs

    counter = trigram_gap_counts.get(key, Counter())
    mle = np.asarray([float(counter.get(int(e), 0) / tot_g) for e in candidate_next_event_ids], dtype=np.float64)
    return lam_g * mle + (1.0 - lam_g) * base_probs


def _build_gap_transition_matrix(
    *,
    gap_trans_counts: Dict[GapBin, Counter[GapBin]],
    gap_trans_totals: Counter[GapBin],
    n_gap_bins: int,
    include_pad_state: bool,
) -> np.ndarray:
    """Build a smoothed gap transition matrix T where T[g, g2] = P(g2|g).

    - Rows with no data fall back to the global gap distribution.
    - Uses add-one smoothing over the *real* bins [0..n_gap_bins-1].
    - If include_pad_state=True, adds an extra row/col for GAP_BIN_PAD which
      behaves like an "unknown" current gap that also falls back to global.
      The PAD column is always 0 probability (we never predict PAD as next gap).
    """
    nb = int(n_gap_bins)
    if nb <= 0:
        raise ValueError("n_gap_bins must be positive")

    n_states = nb + (1 if bool(include_pad_state) else 0)

    # Global next-gap distribution over real bins.
    global_counts = Counter()
    for g, counter in gap_trans_counts.items():
        for g2, cnt in counter.items():
            if 0 <= int(g2) < nb:
                global_counts[int(g2)] += int(cnt)
    global_total = int(sum(global_counts.values()))
    global_probs = np.asarray(
        [_smoothed_prob(int(global_counts.get(i, 0)), global_total, nb) for i in range(nb)],
        dtype=np.float64,
    )

    T = np.zeros((n_states, n_states), dtype=np.float64)
    for g in range(n_states):
        if g >= nb:
            # PAD row
            T[g, :nb] = global_probs
            continue

        tot = int(gap_trans_totals.get(int(g), 0))
        if tot <= 0:
            T[g, :nb] = global_probs
            continue

        # Add-one smoothing over real bins.
        row = np.zeros((nb,), dtype=np.float64)
        counter = gap_trans_counts.get(int(g), Counter())
        for g2 in range(nb):
            row[g2] = float((int(counter.get(int(g2), 0)) + 1) / (tot + nb))
        T[g, :nb] = row

    return T


def _filter_trigram_gap_agesess_counts(
    *,
    trigram_gap_agesess_counts: Dict[Tuple[Context3, GapBin, int, int], Counter[int]],
    trigram_gap_agesess_totals: Counter[Tuple[Context3, GapBin, int, int]],
    age_bin: int,
    session_age_bin: int,
) -> Tuple[Dict[Tuple[Context3, GapBin], Counter[int]], Counter[Tuple[Context3, GapBin]]]:
    out_counts: Dict[Tuple[Context3, GapBin], Counter[int]] = {}
    out_totals: Counter[Tuple[Context3, GapBin]] = Counter()
    a = int(age_bin)
    s = int(session_age_bin)
    for (ctx, g, aa, ss), counter in trigram_gap_agesess_counts.items():
        if int(aa) != a or int(ss) != s:
            continue
        key2 = (ctx, int(g))
        out_counts[key2] = counter
        tot = int(trigram_gap_agesess_totals.get((ctx, int(g), a, s), 0))
        if tot <= 0:
            tot = int(sum(int(v) for v in counter.values()))
        out_totals[key2] = int(tot)
    return out_counts, out_totals


def _build_marginal_gap_counts_from_agesess(
    *,
    trigram_gap_agesess_counts: Dict[Tuple[Context3, GapBin, int, int], Counter[int]],
    trigram_gap_agesess_totals: Counter[Tuple[Context3, GapBin, int, int]],
    needed_age_bins: set[int],
    needed_session_age_bins: set[int],
) -> Tuple[
    Dict[int, Dict[Tuple[Context3, GapBin], Counter[int]]],
    Dict[int, Counter[Tuple[Context3, GapBin]]],
    Dict[int, Dict[Tuple[Context3, GapBin], Counter[int]]],
    Dict[int, Counter[Tuple[Context3, GapBin]]],
]:
    """Build age-only and session-age-only conditioned counts by marginalizing the joint table.

    We only materialize bins that are needed for current predictions to avoid extra memory.
    """
    age_counts_by_a: DefaultDict[int, DefaultDict[Tuple[Context3, GapBin], Counter[int]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    age_totals_by_a: DefaultDict[int, Counter[Tuple[Context3, GapBin]]] = defaultdict(Counter)
    sess_counts_by_s: DefaultDict[int, DefaultDict[Tuple[Context3, GapBin], Counter[int]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    sess_totals_by_s: DefaultDict[int, Counter[Tuple[Context3, GapBin]]] = defaultdict(Counter)

    need_a = {int(x) for x in needed_age_bins}
    need_s = {int(x) for x in needed_session_age_bins}
    for (ctx, g, a, s), counter in trigram_gap_agesess_counts.items():
        aa = int(a)
        ss = int(s)
        key2 = (ctx, int(g))

        tot = int(trigram_gap_agesess_totals.get((ctx, int(g), aa, ss), 0))
        if tot <= 0:
            tot = int(sum(int(v) for v in counter.values()))

        if aa in need_a:
            age_counts_by_a[int(aa)][key2] += counter
            age_totals_by_a[int(aa)][key2] += int(tot)

        if ss in need_s:
            sess_counts_by_s[int(ss)][key2] += counter
            sess_totals_by_s[int(ss)][key2] += int(tot)

    return (
        {int(a): dict(d) for a, d in age_counts_by_a.items()},
        {int(a): Counter(t) for a, t in age_totals_by_a.items()},
        {int(s): dict(d) for s, d in sess_counts_by_s.items()},
        {int(s): Counter(t) for s, t in sess_totals_by_s.items()},
    )


def _compute_success_within_k_full_semimarkov(
    *,
    contexts: Sequence[Context3],
    candidate_next_event_ids: Sequence[int],
    trigram_counts: Dict[Context3, Counter[int]],
    trigram_totals: Counter[Context3],
    trigram_gap_counts: Dict[Tuple[Context3, GapBin], Counter[int]],
    trigram_gap_totals: Counter[Tuple[Context3, GapBin]],
    trigram_gap_counts_age: Dict[Tuple[Context3, GapBin], Counter[int]] | None = None,
    trigram_gap_totals_age: Counter[Tuple[Context3, GapBin]] | None = None,
    age_k: float = 50.0,
    trigram_gap_counts_session: Dict[Tuple[Context3, GapBin], Counter[int]] | None = None,
    trigram_gap_totals_session: Counter[Tuple[Context3, GapBin]] | None = None,
    session_k: float = 50.0,
    gap_trans_counts: Dict[GapBin, Counter[GapBin]],
    gap_trans_totals: Counter[GapBin],
    bigram_counts: Dict[Context2, Counter[int]],
    bigram_totals: Counter[Context2],
    unigram_cond_counts: Dict[int, Counter[int]],
    unigram_cond_totals: Counter[int],
    unigram_next: Counter[int],
    success_event_id: int,
    inactive_event_id: int,
    horizon_k: int,
    gap_k: float,
    include_pad_gap_state: bool = True,
) -> Tuple[Dict[Context3, int], np.ndarray]:
    """Full semi-Markov within-k DP over state (ctx, gap_bin).

    State includes the last-3 events and the last observed gap bin. Each step:
      1) sample next event e ~ P(e|ctx,g) where P interpolates gap-MLE with the
         base smoothed P(e|ctx)
      2) sample next gap g' ~ P(g'|g) (smoothed)
      3) transition to (shift(ctx,e), g')

    Returns:
      ctx_to_idx, p where p[ctx_idx, gap_state] = P(success within k | ctx, gap)
    """
    k = int(horizon_k)
    if k < 0:
        raise ValueError("horizon_k must be >= 0")

    candidate_next = np.asarray([int(e) for e in candidate_next_event_ids], dtype=np.int32)
    vocab_size = int(candidate_next.shape[0])
    if vocab_size <= 0:
        raise ValueError("candidate_next_event_ids is empty")

    # Gap transition model
    nb = int(N_GAP_BINS)
    T_gap = _build_gap_transition_matrix(
        gap_trans_counts=gap_trans_counts,
        gap_trans_totals=gap_trans_totals,
        n_gap_bins=nb,
        include_pad_state=bool(include_pad_gap_state),
    )
    n_gap_states = int(T_gap.shape[0])
    fail_gap_state = int(nb - 1)  # last real bin is 60+ days

    # Index contexts
    ctx_list = [(int(a), int(b), int(c)) for (a, b, c) in contexts]
    ctx_to_idx = {ctx: i for i, ctx in enumerate(ctx_list)}
    n_ctx = int(len(ctx_list))

    # Next context table: (ctx, next_event) -> next_ctx
    next_ctx_idx = np.empty((n_ctx, vocab_size), dtype=np.int32)
    for i, ctx in enumerate(ctx_list):
        b, c = int(ctx[1]), int(ctx[2])
        for j, eid in enumerate(candidate_next.tolist()):
            nxt = (b, c, int(eid))
            next_ctx_idx[i, j] = int(ctx_to_idx[nxt])

    # Terminal masks (depend only on last event)
    last_ids = np.asarray([int(ctx[2]) for ctx in ctx_list], dtype=np.int32)
    success_mask = last_ids == int(success_event_id)
    inactive_mask = last_ids == int(inactive_event_id)

    # -------- Precompute base backoff pieces (same as _compute_success_within_k) --------

    totals3_arr = np.asarray([int(trigram_totals.get(ctx, 0)) for ctx in ctx_list], dtype=np.int32)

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

    unigram_total = int(sum(unigram_next.values()))
    unigram_probs = np.asarray(
        [_smoothed_prob(int(unigram_next.get(int(e), 0)), unigram_total, vocab_size) for e in candidate_next.tolist()],
        dtype=np.float64,
    )

    context_ids = sorted({int(x) for ctx in ctx_list for x in ctx})
    id_to_pos = {int(eid): i for i, eid in enumerate(context_ids)}
    n_ctx_ids = int(len(context_ids))
    n_bigrams = int(n_ctx_ids * n_ctx_ids)

    b_pos = np.asarray([int(id_to_pos[int(ctx[1])]) for ctx in ctx_list], dtype=np.int32)
    c_pos = np.asarray([int(id_to_pos[int(ctx[2])]) for ctx in ctx_list], dtype=np.int32)
    bigram_idx_for_state = (b_pos * n_ctx_ids + c_pos).astype(np.int32)

    totals2_arr = np.zeros((n_bigrams,), dtype=np.int32)
    for (b, c), t in bigram_totals.items():
        bi = int(id_to_pos.get(int(b), -1))
        ci = int(id_to_pos.get(int(c), -1))
        if bi < 0 or ci < 0:
            continue
        totals2_arr[int(bi * n_ctx_ids + ci)] = int(t)

    totals1_arr = np.zeros((n_ctx_ids,), dtype=np.int32)
    for c_id, t in unigram_cond_totals.items():
        pi = id_to_pos.get(int(c_id))
        if pi is None:
            continue
        totals1_arr[int(pi)] = int(t)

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

    l3 = np.where(totals3_arr > 0, totals3_arr.astype(np.float64) / (totals3_arr.astype(np.float64) + BACKOFF_K3), 0.0)
    t2_state = totals2_arr[bigram_idx_for_state].astype(np.float64)
    l2 = np.where(t2_state > 0, t2_state / (t2_state + BACKOFF_K2), 0.0)
    t1_state = totals1_arr[c_pos].astype(np.float64)
    l1 = np.where(t1_state > 0, t1_state / (t1_state + BACKOFF_K1), 0.0)

    w3 = l3
    w2 = (1.0 - l3) * l2
    w1 = (1.0 - l3) * (1.0 - l2) * l1
    w0 = (1.0 - l3) * (1.0 - l2) * (1.0 - l1)

    # -------- Precompute gap-conditioned MLE edges grouped by current gap --------
    totals_gap = np.zeros((n_ctx, n_gap_states), dtype=np.int32)
    gap_src_by_g: List[List[int]] = [[] for _ in range(n_gap_states)]
    gap_dst_by_g: List[List[int]] = [[] for _ in range(n_gap_states)]
    gap_w_by_g: List[List[int]] = [[] for _ in range(n_gap_states)]

    for (ctx, g), counter in trigram_gap_counts.items():
        gi = int(g)
        if gi < 0 or gi >= n_gap_states:
            continue
        src = ctx_to_idx.get((int(ctx[0]), int(ctx[1]), int(ctx[2])))
        if src is None:
            continue
        tot_g = int(trigram_gap_totals.get((ctx, int(g)), 0))
        if tot_g <= 0:
            continue
        totals_gap[int(src), int(gi)] = int(tot_g)
        for eid, cnt in counter.items():
            gap_src_by_g[int(gi)].append(int(src))
            gap_dst_by_g[int(gi)].append(int(ctx_to_idx[_shift_context((int(ctx[0]), int(ctx[1]), int(ctx[2])), int(eid))]))
            gap_w_by_g[int(gi)].append(int(cnt))

    # Optional: separate conditioned counts (age-only and session-age-only)
    age_counts = trigram_gap_counts_age if trigram_gap_counts_age is not None else {}
    age_totals = trigram_gap_totals_age if trigram_gap_totals_age is not None else Counter()
    totals_gap_age = np.zeros((n_ctx, n_gap_states), dtype=np.int32)
    gap_src_by_g_age: List[List[int]] = [[] for _ in range(n_gap_states)]
    gap_dst_by_g_age: List[List[int]] = [[] for _ in range(n_gap_states)]
    gap_w_by_g_age: List[List[int]] = [[] for _ in range(n_gap_states)]

    for (ctx, g), counter in age_counts.items():
        gi = int(g)
        if gi < 0 or gi >= n_gap_states:
            continue
        src = ctx_to_idx.get((int(ctx[0]), int(ctx[1]), int(ctx[2])))
        if src is None:
            continue
        tot_g = int(age_totals.get((ctx, int(g)), 0))
        if tot_g <= 0:
            continue
        totals_gap_age[int(src), int(gi)] = int(tot_g)
        for eid, cnt in counter.items():
            gap_src_by_g_age[int(gi)].append(int(src))
            gap_dst_by_g_age[int(gi)].append(
                int(ctx_to_idx[_shift_context((int(ctx[0]), int(ctx[1]), int(ctx[2])), int(eid))])
            )
            gap_w_by_g_age[int(gi)].append(int(cnt))

    sess_counts = trigram_gap_counts_session if trigram_gap_counts_session is not None else {}
    sess_totals = trigram_gap_totals_session if trigram_gap_totals_session is not None else Counter()
    totals_gap_sess = np.zeros((n_ctx, n_gap_states), dtype=np.int32)
    gap_src_by_g_sess: List[List[int]] = [[] for _ in range(n_gap_states)]
    gap_dst_by_g_sess: List[List[int]] = [[] for _ in range(n_gap_states)]
    gap_w_by_g_sess: List[List[int]] = [[] for _ in range(n_gap_states)]

    for (ctx, g), counter in sess_counts.items():
        gi = int(g)
        if gi < 0 or gi >= n_gap_states:
            continue
        src = ctx_to_idx.get((int(ctx[0]), int(ctx[1]), int(ctx[2])))
        if src is None:
            continue
        tot_g = int(sess_totals.get((ctx, int(g)), 0))
        if tot_g <= 0:
            continue
        totals_gap_sess[int(src), int(gi)] = int(tot_g)
        for eid, cnt in counter.items():
            gap_src_by_g_sess[int(gi)].append(int(src))
            gap_dst_by_g_sess[int(gi)].append(
                int(ctx_to_idx[_shift_context((int(ctx[0]), int(ctx[1]), int(ctx[2])), int(eid))])
            )
            gap_w_by_g_sess[int(gi)].append(int(cnt))

    # -------- DP --------
    p = np.zeros((n_ctx, n_gap_states), dtype=np.float64)
    p[success_mask, :] = 1.0
    p[inactive_mask, :] = 0.0
    if 0 <= fail_gap_state < n_gap_states:
        # If holding time since the last event is already 60+ days, treat as inactive failure.
        p[:, int(fail_gap_state)] = 0.0
        p[success_mask, int(fail_gap_state)] = 1.0

    for _ in range(int(k)):
        # 1) incorporate next-gap uncertainty: U[next_ctx, g] = E_{g'~T_gap[g]} p[next_ctx, g']
        # If the next holding time is 60+ days, the journey becomes inactive before the next event.
        # Model this by forcing the 60+ day gap bin to contribute 0 future success probability.
        if 0 <= fail_gap_state < n_gap_states:
            p_gap = p.copy()
            p_gap[:, int(fail_gap_state)] = 0.0
            p_gap[success_mask, int(fail_gap_state)] = 1.0
            U = p_gap @ T_gap.T
        else:
            U = p @ T_gap.T

        new_p = np.zeros_like(p)
        for gi in range(n_gap_states):
            u_vec = U[:, int(gi)]

            # Base expectation under smoothed P(e|ctx), applied to value u_vec( next_ctx )
            u_next = u_vec[next_ctx_idx]
            exp0 = u_next @ unigram_probs
            probs1_for_state = probs1[c_pos]
            exp1 = (u_next * probs1_for_state).sum(axis=1)

            if src2_edges_arr.size > 0:
                weighted2 = w2_edges_arr * u_vec[dst2_edges_arr]
                sum2 = np.bincount(src2_edges_arr, weights=weighted2, minlength=n_bigrams)
            else:
                sum2 = np.zeros((n_bigrams,), dtype=np.float64)
            exp2_bigram = np.zeros((n_bigrams,), dtype=np.float64)
            mask2 = totals2_arr > 0
            if bool(mask2.any()):
                exp2_bigram[mask2] = sum2[mask2] / totals2_arr[mask2].astype(np.float64)
            exp2 = exp2_bigram[bigram_idx_for_state]

            if src_edges_arr.size > 0:
                weighted3 = w_edges_arr * u_vec[dst_edges_arr]
                sum3 = np.bincount(src_edges_arr, weights=weighted3, minlength=n_ctx)
            else:
                sum3 = np.zeros((n_ctx,), dtype=np.float64)
            exp3 = np.zeros((n_ctx,), dtype=np.float64)
            mask3 = totals3_arr > 0
            if bool(mask3.any()):
                exp3[mask3] = sum3[mask3] / totals3_arr[mask3].astype(np.float64)

            base_exp = w3 * exp3 + w2 * exp2 + w1 * exp1 + w0 * exp0

            # Gap-conditioned MLE expectation over next event (base)
            tot_vec = totals_gap[:, int(gi)].astype(np.float64)
            if gap_src_by_g[int(gi)]:
                src_arr = np.asarray(gap_src_by_g[int(gi)], dtype=np.int32)
                dst_arr = np.asarray(gap_dst_by_g[int(gi)], dtype=np.int32)
                w_arr = np.asarray(gap_w_by_g[int(gi)], dtype=np.float64)
                weighted = w_arr * u_vec[dst_arr]
                sumg = np.bincount(src_arr, weights=weighted, minlength=n_ctx)
            else:
                sumg = np.zeros((n_ctx,), dtype=np.float64)
            mle_exp = np.zeros((n_ctx,), dtype=np.float64)
            maskg = tot_vec > 0
            if bool(maskg.any()):
                mle_exp[maskg] = sumg[maskg] / tot_vec[maskg]

            lam = np.where(tot_vec > 0, tot_vec / (tot_vec + float(gap_k)), 0.0)

            p_gap = lam * mle_exp + (1.0 - lam) * base_exp

            # Optional age-only MLE over next event
            tot_vec_a = totals_gap_age[:, int(gi)].astype(np.float64)
            if gap_src_by_g_age[int(gi)]:
                src_arr = np.asarray(gap_src_by_g_age[int(gi)], dtype=np.int32)
                dst_arr = np.asarray(gap_dst_by_g_age[int(gi)], dtype=np.int32)
                w_arr = np.asarray(gap_w_by_g_age[int(gi)], dtype=np.float64)
                weighted = w_arr * u_vec[dst_arr]
                suma = np.bincount(src_arr, weights=weighted, minlength=n_ctx)
            else:
                suma = np.zeros((n_ctx,), dtype=np.float64)

            mle_exp_a = np.zeros((n_ctx,), dtype=np.float64)
            maska = tot_vec_a > 0
            if bool(maska.any()):
                mle_exp_a[maska] = suma[maska] / tot_vec_a[maska]
            lam_a = np.where(tot_vec_a > 0, tot_vec_a / (tot_vec_a + float(age_k)), 0.0)
            p_age = lam_a * mle_exp_a + (1.0 - lam_a) * p_gap

            # Optional session-age-only MLE over next event
            tot_vec_s = totals_gap_sess[:, int(gi)].astype(np.float64)
            if gap_src_by_g_sess[int(gi)]:
                src_arr = np.asarray(gap_src_by_g_sess[int(gi)], dtype=np.int32)
                dst_arr = np.asarray(gap_dst_by_g_sess[int(gi)], dtype=np.int32)
                w_arr = np.asarray(gap_w_by_g_sess[int(gi)], dtype=np.float64)
                weighted = w_arr * u_vec[dst_arr]
                sums = np.bincount(src_arr, weights=weighted, minlength=n_ctx)
            else:
                sums = np.zeros((n_ctx,), dtype=np.float64)

            mle_exp_s = np.zeros((n_ctx,), dtype=np.float64)
            masks = tot_vec_s > 0
            if bool(masks.any()):
                mle_exp_s[masks] = sums[masks] / tot_vec_s[masks]
            lam_s = np.where(tot_vec_s > 0, tot_vec_s / (tot_vec_s + float(session_k)), 0.0)
            new_p[:, int(gi)] = lam_s * mle_exp_s + (1.0 - lam_s) * p_age

        new_p[success_mask, :] = 1.0
        new_p[inactive_mask, :] = 0.0
        if 0 <= fail_gap_state < n_gap_states:
            new_p[:, int(fail_gap_state)] = 0.0
            new_p[success_mask, int(fail_gap_state)] = 1.0
        p = new_p

    return ctx_to_idx, p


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
    use_age_session_bins: bool = True,
    age_bin_edges_events: Sequence[int] = AGE_BIN_EDGES_EVENTS_DEFAULT,
    session_age_edges_seconds: Sequence[int] = SESSION_AGE_EDGES_SECONDS_DEFAULT,
) -> Tuple[
    Dict[Context3, Counter[int]],
    Counter[Context3],
    Dict[Tuple[Context3, GapBin], Counter[int]],
    Counter[Tuple[Context3, GapBin]],
    Dict[GapBin, Counter[GapBin]],
    Counter[GapBin],
    Dict[Context2, Counter[int]],
    Counter[Context2],
    Dict[int, Counter[int]],
    Counter[int],
    Counter[int],
    Dict[str, Context3],
    Dict[str, GapBin],
    Dict[Tuple[Context3, GapBin, int, int], Counter[int]],
    Counter[Tuple[Context3, GapBin, int, int]],
    Dict[str, int],
    Dict[str, int],
    pd.Timestamp,
]:
    """Stream events across all logs, concatenating by id, and build Markov counts.

    Returns:
        trigram_counts, trigram_totals,
        trigram_gap_counts, trigram_gap_totals,
        trigram_gap_agesess_counts, trigram_gap_agesess_totals,
        gap_trans_counts, gap_trans_totals,
        bigram_counts, bigram_totals,
        unigram_cond_counts, unigram_cond_totals,
        unigram_next,
        ongoing_contexts_by_id, ongoing_gap_bins_by_id,
        ongoing_age_bins_by_id, ongoing_session_age_bins_by_id,
        global_latest_timestamp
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

    trigram_gap_counts: DefaultDict[Tuple[Context3, GapBin], Counter[int]] = defaultdict(Counter)
    trigram_gap_totals: Counter[Tuple[Context3, GapBin]] = Counter()

    trigram_gap_agesess_counts: DefaultDict[Tuple[Context3, GapBin, int, int], Counter[int]] = defaultdict(Counter)
    trigram_gap_agesess_totals: Counter[Tuple[Context3, GapBin, int, int]] = Counter()

    gap_trans_counts: DefaultDict[GapBin, Counter[GapBin]] = defaultdict(Counter)
    gap_trans_totals: Counter[GapBin] = Counter()

    bigram_counts: DefaultDict[Context2, Counter[int]] = defaultdict(Counter)
    bigram_totals: Counter[Context2] = Counter()

    unigram_cond_counts: DefaultDict[int, Counter[int]] = defaultdict(Counter)
    unigram_cond_totals: Counter[int] = Counter()

    unigram_next: Counter[int] = Counter()

    last3_by_id: Dict[str, List[int]] = {}
    last3_times_by_id: Dict[str, List[pd.Timestamp]] = {}
    last_time_by_id: Dict[str, pd.Timestamp] = {}
    first_time_by_id: Dict[str, pd.Timestamp] = {}
    n_events_by_id: Dict[str, int] = {}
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

            if user_id not in first_time_by_id:
                first_time_by_id[user_id] = pd.Timestamp(event_time)

            n_prev_events = int(n_events_by_id.get(user_id, 0))

            last3 = last3_by_id.get(user_id)
            if last3 is None:
                last3 = []

            if len(last3) == 3:
                ctx = (int(last3[0]), int(last3[1]), int(last3[2]))
                times3 = last3_times_by_id.get(user_id, [])
                gap_bin = GAP_BIN_PAD
                if len(times3) == 3:
                    dt = float((times3[2] - times3[1]).total_seconds())
                    gap_bin = _gap_to_bin(dt)

                    # Learn gap dynamics: gap_t -> gap_{t+1}
                    dt_next = float((pd.Timestamp(event_time) - times3[2]).total_seconds())
                    next_gap_bin = _gap_to_bin(dt_next)
                    gap_trans_counts[int(gap_bin)][int(next_gap_bin)] += 1
                    gap_trans_totals[int(gap_bin)] += 1

                trigram_counts[ctx][event_id] += 1
                trigram_totals[ctx] += 1
                unigram_next[event_id] += 1

                trigram_gap_counts[(ctx, int(gap_bin))][event_id] += 1
                trigram_gap_totals[(ctx, int(gap_bin))] += 1

                if bool(use_age_session_bins):
                    age_bin = _bin_by_edges_int(n_prev_events, age_bin_edges_events)
                    start_time = first_time_by_id.get(user_id, times3[0] if times3 else pd.Timestamp(event_time))
                    sess_age_s = float((times3[-1] - pd.Timestamp(start_time)).total_seconds()) if times3 else 0.0
                    sess_bin = _bin_by_edges_float(sess_age_s, session_age_edges_seconds)
                    key4 = (ctx, int(gap_bin), int(age_bin), int(sess_bin))
                    trigram_gap_agesess_counts[key4][event_id] += 1
                    trigram_gap_agesess_totals[key4] += 1

                b, c = int(last3[1]), int(last3[2])
                bigram_counts[(b, c)][event_id] += 1
                bigram_totals[(b, c)] += 1

                last1 = int(last3[2])
                unigram_cond_counts[last1][event_id] += 1
                unigram_cond_totals[last1] += 1

            last3.append(int(event_id))
            if len(last3) > 3:
                last3 = last3[-3:]

            times3 = last3_times_by_id.get(user_id)
            if times3 is None:
                times3 = []
            times3.append(pd.Timestamp(event_time))
            if len(times3) > 3:
                times3 = times3[-3:]

            last3_by_id[user_id] = last3
            last3_times_by_id[user_id] = times3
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

            n_events_by_id[user_id] = int(n_prev_events + 1)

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
    ongoing_gap_bins: Dict[str, GapBin] = {}
    ongoing_age_bins: Dict[str, int] = {}
    ongoing_session_age_bins: Dict[str, int] = {}
    for user_id, last_time in last_time_by_id.items():
        if user_id in terminated_success:
            continue

        inactive_days = int((global_latest - last_time).days)
        last3 = last3_by_id.get(user_id, [])
        ctx = _pad_context_left(last3, pad_id=int(vocab[PAD_TOKEN]))
        times3 = last3_times_by_id.get(user_id, [])
        gap_bin = GAP_BIN_PAD
        if len(times3) >= 2:
            dt = float((times3[-1] - times3[-2]).total_seconds())
            gap_bin = _gap_to_bin(dt)

        if inactive_days >= int(inactivity_days_for_unsuccessful):
            trigram_counts[ctx][inactive_id] += 1
            trigram_totals[ctx] += 1
            unigram_next[inactive_id] += 1

            trigram_gap_counts[(ctx, int(gap_bin))][inactive_id] += 1
            trigram_gap_totals[(ctx, int(gap_bin))] += 1

            if bool(use_age_session_bins):
                n_events = int(n_events_by_id.get(user_id, 0))
                age_bin = _bin_by_edges_int(n_events, age_bin_edges_events)
                start_time = first_time_by_id.get(user_id, pd.Timestamp(last_time))
                sess_age_s = float((pd.Timestamp(last_time) - pd.Timestamp(start_time)).total_seconds())
                sess_bin = _bin_by_edges_float(sess_age_s, session_age_edges_seconds)
                key4 = (ctx, int(gap_bin), int(age_bin), int(sess_bin))
                trigram_gap_agesess_counts[key4][inactive_id] += 1
                trigram_gap_agesess_totals[key4] += 1

            b, c = int(ctx[1]), int(ctx[2])
            bigram_counts[(b, c)][inactive_id] += 1
            bigram_totals[(b, c)] += 1

            last1 = int(ctx[2])
            unigram_cond_counts[last1][inactive_id] += 1
            unigram_cond_totals[last1] += 1
        else:
            ongoing_contexts[user_id] = ctx
            ongoing_gap_bins[user_id] = int(gap_bin)
            if bool(use_age_session_bins):
                n_events = int(n_events_by_id.get(user_id, 0))
                ongoing_age_bins[user_id] = _bin_by_edges_int(n_events, age_bin_edges_events)
                start_time = first_time_by_id.get(user_id, pd.Timestamp(last_time))
                sess_age_s = float((pd.Timestamp(last_time) - pd.Timestamp(start_time)).total_seconds())
                ongoing_session_age_bins[user_id] = _bin_by_edges_float(sess_age_s, session_age_edges_seconds)

    return (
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
        "--gap-bin-edges-seconds",
        type=str,
        default="",
        help=(
            "Optional comma-separated list of gap-bin upper edges in seconds (e.g. '60,300,1800,...'). "
            "If provided, overrides the built-in GAP_BIN_EDGES_SECONDS (and updates N_GAP_BINS accordingly)."
        ),
    )

    parser.add_argument(
        "--counts-cache",
        type=str,
        default="artifacts/semimarkov_counts.joblib",
        help=(
            "Path to a joblib cache for the streamed count artifacts. "
            "If present and inputs match, the script skips re-counting."
        ),
    )
    parser.add_argument(
        "--recount",
        action="store_true",
        help="Force rebuilding counts even if a cache exists.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable loading/saving the counts cache.",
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
        "--semi-markov",
        dest="semi_markov",
        action="store_true",
        default=True,
        help=(
            "(Default) Use full semi-Markov DP over (context, time-gap-bin) with gap time bins. "
            "Use --no-semi-markov to revert to the plain Markov model."
        ),
    )
    parser.add_argument(
        "--no-semi-markov",
        dest="semi_markov",
        action="store_false",
        help="Disable semi-Markov and run the plain context-only Markov model.",
    )
    parser.add_argument(
        "--gap-k",
        type=float,
        default=20.0,
        help=(
            "Interpolation strength for gap-binned first-step model. Larger => use gap-binned MLE less unless many counts."
        ),
    )

    parser.add_argument(
        "--use-age-session-bins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Condition P(next_event|context,gap) additionally on two coarse bins: "
            "(1) journey age in #events and (2) time since journey start. "
            "Default: enabled. Use --no-use-age-session-bins to disable."
        ),
    )
    parser.add_argument(
        "--age-bin-edges-events",
        type=str,
        default=",".join(str(x) for x in AGE_BIN_EDGES_EVENTS_DEFAULT),
        help=(
            "Comma-separated upper edges for journey age bins in number of events. "
            "Example: '3,6,12,24' -> bins {<=3,4-6,7-12,13-24,>24}."
        ),
    )
    parser.add_argument(
        "--session-age-edges-seconds",
        type=str,
        default=",".join(str(x) for x in SESSION_AGE_EDGES_SECONDS_DEFAULT),
        help=(
            "Comma-separated upper edges for time-since-start bins in seconds. "
            "Example: '21600,86400,604800,5184000,15552000' -> bins {<=6h,6h-1d,1d-7d,7d-60d,60d-180d,>180d}."
        ),
    )
    parser.add_argument(
        "--age-session-k",
        type=float,
        default=50.0,
        help=(
            "Interpolation strength for the (gap,age_bin,session_age_bin)-conditioned MLE. "
            "Larger => trust those conditioned counts less unless many observations."
        ),
    )
    parser.add_argument(
        "--age-k",
        type=float,
        default=None,
        help=(
            "Optional interpolation strength for age-bin conditioning alone (marginalizing over session-age bins). "
            "If omitted, defaults to --age-session-k."
        ),
    )
    parser.add_argument(
        "--session-k",
        type=float,
        default=None,
        help=(
            "Optional interpolation strength for session-age conditioning alone (marginalizing over age bins). "
            "If omitted, defaults to --age-session-k."
        ),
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


def _make_counts_cache_key(
    *,
    event_log_paths: Sequence[Path],
    event_definitions_path: Path,
    success_event: str,
    inactivity_days_for_unsuccessful: int,
    chunksize: int,
    timestamp_policy: str,
    dedupe_policy: str,
    use_age_session_bins: bool,
    age_bin_edges_events: Sequence[int],
    session_age_edges_seconds: Sequence[int],
) -> Dict[str, Any]:
    logs_meta: List[Dict[str, Any]] = []
    for p in event_log_paths:
        st = p.stat()
        logs_meta.append(
            {
                "path": str(p),
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
            }
        )
    return {
        "schema_version": 2,
        "event_logs": logs_meta,
        "event_definitions_path": str(event_definitions_path),
        "success_event": str(success_event),
        "inactivity_days_for_unsuccessful": int(inactivity_days_for_unsuccessful),
        "chunksize": int(chunksize),
        "timestamp_policy": str(timestamp_policy),
        "dedupe_policy": str(dedupe_policy),
        "gap_bin_edges_seconds": [int(x) for x in GAP_BIN_EDGES_SECONDS],
        "n_gap_bins": int(N_GAP_BINS),
        "use_age_session_bins": bool(use_age_session_bins),
        "age_bin_edges_events": [int(x) for x in age_bin_edges_events],
        "session_age_edges_seconds": [int(x) for x in session_age_edges_seconds],
    }


def _normalize_counts_cache_key(key: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize cache keys across schema versions for compatibility checks."""
    if not isinstance(key, dict):
        return {}
    out: Dict[str, Any] = dict(key)

    # Defaults for fields introduced after schema_version=1.
    out.setdefault("use_age_session_bins", False)
    out.setdefault("age_bin_edges_events", [int(x) for x in AGE_BIN_EDGES_EVENTS_DEFAULT])
    out.setdefault("session_age_edges_seconds", [int(x) for x in SESSION_AGE_EDGES_SECONDS_DEFAULT])

    # Ensure list-of-int normalization.
    if "gap_bin_edges_seconds" in out:
        out["gap_bin_edges_seconds"] = [int(x) for x in list(out["gap_bin_edges_seconds"]) if str(x).strip()]
    if "age_bin_edges_events" in out:
        out["age_bin_edges_events"] = [int(x) for x in list(out["age_bin_edges_events"]) if str(x).strip()]
    if "session_age_edges_seconds" in out:
        out["session_age_edges_seconds"] = [int(x) for x in list(out["session_age_edges_seconds"]) if str(x).strip()]

    # Ignore schema version differences for equality checks.
    out["schema_version"] = 2
    return out


def _load_or_build_counts(
    *,
    cache_path: Path,
    use_cache: bool,
    force_recount: bool,
    cache_key: Dict[str, Any],
    build_kwargs: Dict[str, Any],
) -> Tuple[
    Dict[Context3, Counter[int]],
    Counter[Context3],
    Dict[Tuple[Context3, GapBin], Counter[int]],
    Counter[Tuple[Context3, GapBin]],
    Dict[Tuple[Context3, GapBin, int, int], Counter[int]],
    Counter[Tuple[Context3, GapBin, int, int]],
    Dict[GapBin, Counter[GapBin]],
    Counter[GapBin],
    Dict[Context2, Counter[int]],
    Counter[Context2],
    Dict[int, Counter[int]],
    Counter[int],
    Counter[int],
    Dict[str, Context3],
    Dict[str, GapBin],
    Dict[str, int],
    Dict[str, int],
    pd.Timestamp,
]:
    if use_cache and (not force_recount) and cache_path.exists():
        try:
            blob = joblib.load(cache_path)
            if (
                isinstance(blob, dict)
                and "counts" in blob
                and _normalize_counts_cache_key(blob.get("cache_key", {})) == _normalize_counts_cache_key(cache_key)
            ):
                LOGGER.info("Loaded cached counts from %s", cache_path)
                return blob["counts"]
            LOGGER.info("Counts cache present but key mismatch; rebuilding: %s", cache_path)
        except Exception as exc:
            LOGGER.warning("Failed to load counts cache %s (%s); rebuilding.", cache_path, exc)

    counts = _build_markov_counts_from_event_logs(**build_kwargs)

    if use_cache:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"cache_key": cache_key, "counts": counts}, cache_path)
            LOGGER.info("Saved counts cache to %s", cache_path)
        except Exception as exc:
            LOGGER.warning("Failed to save counts cache to %s (%s)", cache_path, exc)

    return counts


def main() -> None:
    args = parse_args()

    if str(getattr(args, "gap_bin_edges_seconds", "")).strip():
        edges = [int(p.strip()) for p in str(args.gap_bin_edges_seconds).split(",") if p.strip()]
        _set_gap_bins(edges)

    age_bin_edges_events = [
        int(p.strip()) for p in str(getattr(args, "age_bin_edges_events", "")).split(",") if p.strip()
    ]
    session_age_edges_seconds = [
        int(p.strip()) for p in str(getattr(args, "session_age_edges_seconds", "")).split(",") if p.strip()
    ]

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
        "Counting (streaming) then solving (DP); timestamp_policy=%s dedupe_policy=%s",
        str(args.timestamp_policy),
        str(args.dedupe_policy),
    )

    use_cache = (not bool(args.no_cache)) and bool(str(args.counts_cache).strip())
    cache_path = Path(str(args.counts_cache))
    cache_key = _make_counts_cache_key(
        event_log_paths=event_log_paths,
        event_definitions_path=event_definitions_path,
        success_event=success_event,
        inactivity_days_for_unsuccessful=inactivity_days_for_unsuccessful,
        chunksize=int(args.chunksize),
        timestamp_policy=str(args.timestamp_policy),
        dedupe_policy=str(args.dedupe_policy),
        use_age_session_bins=bool(getattr(args, "use_age_session_bins", False)),
        age_bin_edges_events=age_bin_edges_events,
        session_age_edges_seconds=session_age_edges_seconds,
    )
    counts = _load_or_build_counts(
        cache_path=cache_path,
        use_cache=bool(use_cache),
        force_recount=bool(args.recount),
        cache_key=cache_key,
        build_kwargs={
            "event_log_paths": event_log_paths,
            "vocab": vocab,
            "success_event": success_event,
            "inactivity_days_for_unsuccessful": inactivity_days_for_unsuccessful,
            "chunksize": int(args.chunksize),
            "timestamp_policy": str(args.timestamp_policy),
            "dedupe_policy": str(args.dedupe_policy),
            "use_age_session_bins": bool(getattr(args, "use_age_session_bins", False)),
            "age_bin_edges_events": age_bin_edges_events,
            "session_age_edges_seconds": session_age_edges_seconds,
        },
    )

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
            global_latest,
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
            global_latest,
        ) = counts
    else:
        raise ValueError(f"Unexpected counts tuple length: {len(counts)}")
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
    event_id_to_index: Dict[int, int] = {int(e): i for i, e in enumerate(candidate_event_ids)}

    transition_rows: List[Dict[str, Any]] = []
    if bool(args.semi_markov):
        for (ctx, gap_bin), counter in trigram_gap_counts.items():
            total = int(trigram_gap_totals.get((ctx, int(gap_bin)), 0))
            if total <= 0:
                continue
            sum_probs = 0.0

            prob_vec = _compute_first_step_with_gap(
                ctx=ctx,
                gap_bin=int(gap_bin),
                candidate_next_event_ids=candidate_event_ids,
                trigram_gap_counts=trigram_gap_counts,
                trigram_gap_totals=trigram_gap_totals,
                gap_k=float(args.gap_k),
                trigram_counts=trigram_counts,
                trigram_totals=trigram_totals,
                bigram_counts=bigram_counts,
                bigram_totals=bigram_totals,
                unigram_cond_counts=unigram_cond_counts,
                unigram_cond_totals=unigram_cond_totals,
                unigram_next=unigram_next,
            )

            ctx_names = [id_to_name.get(int(x), id_to_name.get(unk_id, "<UNK>")) for x in ctx]
            for next_id, raw_count in counter.items():
                next_name = id_to_name.get(int(next_id), id_to_name.get(unk_id, "<UNK>"))
                j = event_id_to_index.get(int(next_id))
                prob = float(prob_vec[j]) if j is not None else 0.0

                sum_probs += float(prob)
                transition_rows.append(
                    {
                        "context_event_1": ctx_names[0],
                        "context_event_2": ctx_names[1],
                        "context_event_3": ctx_names[2],
                        "gap_bin": int(gap_bin),
                        "next_event": next_name,
                        "count": int(raw_count),
                        "context_total": int(total),
                        "probability": float(prob),
                        "unseen_probability_mass": 0.0,
                    }
                )

            unseen_mass = float(max(0.0, min(1.0, 1.0 - sum_probs)))
            if counter:
                for i in range(len(transition_rows) - len(counter), len(transition_rows)):
                    transition_rows[i]["unseen_probability_mass"] = unseen_mass
    else:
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
            *( ["gap_bin"] if bool(args.semi_markov) else [] ),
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
    p_full_ctx: Dict[Context3, float] | None = None
    p_full_sm: np.ndarray | None = None
    ctx_to_idx_sm: Dict[Context3, int] | None = None
    if bool(args.semi_markov):
        use_age_sess = bool(getattr(args, "use_age_session_bins", False))
        if use_age_sess and (not trigram_gap_agesess_counts or not ongoing_age_bins or not ongoing_session_age_bins):
            LOGGER.warning(
                "--use-age-session-bins requested, but the loaded counts artifact does not include conditioned counts/bins. "
                "Rebuild with --recount to enable age/session conditioning. Falling back to gap-only semi-Markov."
            )
            use_age_sess = False

        if not use_age_sess:
            ctx_to_idx_sm, p_full_sm = _compute_success_within_k_full_semimarkov(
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
                success_event_id=ship_id_int,
                inactive_event_id=inactive_id_int,
                horizon_k=int(args.horizon_k),
                gap_k=float(args.gap_k),
                include_pad_gap_state=True,
            )
        else:
            # We'll solve once per (age_bin, session_age_bin) observed among ongoing journeys.
            p_by_id: Dict[str, float] = {}
            groups: DefaultDict[Tuple[int, int], List[str]] = defaultdict(list)
            for user_id in ongoing_contexts.keys():
                a = int(ongoing_age_bins.get(user_id, 0))
                s = int(ongoing_session_age_bins.get(user_id, 0))
                groups[(a, s)].append(user_id)

            age_k = float(getattr(args, "age_k", None)) if getattr(args, "age_k", None) is not None else float(getattr(args, "age_session_k", 50.0))
            session_k = float(getattr(args, "session_k", None)) if getattr(args, "session_k", None) is not None else float(getattr(args, "age_session_k", 50.0))

            needed_age_bins = {int(a) for (a, _s) in groups.keys()}
            needed_session_bins = {int(s) for (_a, s) in groups.keys()}
            (
                age_counts_by_a,
                age_totals_by_a,
                sess_counts_by_s,
                sess_totals_by_s,
            ) = _build_marginal_gap_counts_from_agesess(
                trigram_gap_agesess_counts=trigram_gap_agesess_counts,
                trigram_gap_agesess_totals=trigram_gap_agesess_totals,
                needed_age_bins=needed_age_bins,
                needed_session_age_bins=needed_session_bins,
            )

            LOGGER.info(
                "Using age/session conditioning: solving %d DP(s) for %d ongoing journeys",
                len(groups),
                len(ongoing_contexts),
            )

            # ctx_to_idx is identical across solves; reuse from the first one.
            for (a, s), ids_in_group in groups.items():
                age_counts2 = age_counts_by_a.get(int(a), {})
                age_totals2 = age_totals_by_a.get(int(a), Counter())
                sess_counts2 = sess_counts_by_s.get(int(s), {})
                sess_totals2 = sess_totals_by_s.get(int(s), Counter())
                ctx_to_idx_tmp, p_mat_tmp = _compute_success_within_k_full_semimarkov(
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
                    success_event_id=ship_id_int,
                    inactive_event_id=inactive_id_int,
                    horizon_k=int(args.horizon_k),
                    gap_k=float(args.gap_k),
                    include_pad_gap_state=True,
                )
                if ctx_to_idx_sm is None:
                    ctx_to_idx_sm = ctx_to_idx_tmp

                for user_id in ids_in_group:
                    ctx = ongoing_contexts[user_id]
                    gap_bin = int(ongoing_gap_bins.get(user_id, GAP_BIN_PAD))
                    gap_state = int(gap_bin)
                    if gap_state < 0 or gap_state >= int(p_mat_tmp.shape[1]):
                        gap_state = int(min(max(gap_state, 0), int(p_mat_tmp.shape[1]) - 1))
                    p_by_id[user_id] = float(p_mat_tmp[int(ctx_to_idx_tmp[ctx]), int(gap_state)])

            # Store a dummy matrix for downstream code paths; per-id lookup handled below.
            p_full_sm = None
    else:
        p_full_ctx = _compute_success_within_k(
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
        if bool(args.semi_markov):
            if p_full_sm is None:
                # Age/session-conditioned path stored per-id probabilities.
                ship_prob = float(p_by_id.get(user_id, 0.0))  # type: ignore[name-defined]
            else:
                assert ctx_to_idx_sm is not None
                gap_bin = int(ongoing_gap_bins.get(user_id, GAP_BIN_PAD))
                gap_state = int(gap_bin)
                if gap_state < 0 or gap_state >= int(p_full_sm.shape[1]):
                    gap_state = int(min(max(gap_state, 0), int(p_full_sm.shape[1]) - 1))
                ship_prob = float(p_full_sm[int(ctx_to_idx_sm[ctx]), int(gap_state)])
        else:
            ship_prob = float(p_full_ctx.get(ctx, 0.0)) if p_full_ctx is not None else 0.0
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
