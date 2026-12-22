from __future__ import annotations

"""Utilities to produce presentation-friendly views of a 3rd-order Markov model.

Why this exists
---------------
A 3rd-order Markov model is conditioned on a *context* of 3 previous events
(and, in the semi-Markov variant, a gap bin). That means the raw transition
object is a sparse high-dimensional tensor, not a single interpretable matrix.

This script converts the exported transitions CSV into a few slide-ready views:
  1) Top context slices heatmap: rows are the most frequent contexts, columns
     are the most relevant next events.
  2) Collapsed 1st-order transition heatmap: marginalize over higher-order
     history by summing raw counts by (last_event -> next_event).
  3) Edge CSVs for external graph tools (Gephi, Sankey builders, etc.).

Inputs
------
Works with either of these CSV schemas:
  - markov3_predict.py export:
      context_event_1, context_event_2, context_event_3, next_event,
      count, context_total, probability, unseen_probability_mass
  - semimarkov3 export (adds gap_bin):
      context_event_1, context_event_2, context_event_3, gap_bin, next_event,
      count, context_total, probability, unseen_probability_mass

Example
-------
python markov3_presentation_views.py \
  --transitions-csv outputs/markov3_transitions.csv \
  --outdir outputs/markov3_presentation
"""

import argparse
from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLS_BASE = [
    "context_event_1",
    "context_event_2",
    "context_event_3",
    "next_event",
    "count",
    "context_total",
    "probability",
]


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_transitions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))

    header = pd.read_csv(path, nrows=0)
    cols = list(header.columns)

    required = list(REQUIRED_COLS_BASE)
    if "gap_bin" in cols:
        required.insert(3, "gap_bin")

    missing = [c for c in required if c not in cols]
    if missing:
        raise ValueError(f"Transitions CSV missing required columns: {missing}. Found: {cols}")

    usecols = required + (["unseen_probability_mass"] if "unseen_probability_mass" in cols else [])

    df = pd.read_csv(path, usecols=usecols, low_memory=False)

    # Basic dtype hygiene
    if "gap_bin" in df.columns:
        df["gap_bin"] = pd.to_numeric(df["gap_bin"], errors="coerce").fillna(-1).astype(int)

    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(int)
    df["context_total"] = pd.to_numeric(df["context_total"], errors="coerce").fillna(0).astype(int)
    df["probability"] = pd.to_numeric(df["probability"], errors="coerce").fillna(0.0).astype(float)

    for c in ["context_event_1", "context_event_2", "context_event_3", "next_event"]:
        df[c] = df[c].astype(str)

    return df


def _context_cols(df: pd.DataFrame) -> List[str]:
    cols = ["context_event_1", "context_event_2", "context_event_3"]
    if "gap_bin" in df.columns:
        cols.append("gap_bin")
    return cols


def _make_context_label(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    if "gap_bin" in cols:
        return (
            df["context_event_1"].astype(str)
            + " | "
            + df["context_event_2"].astype(str)
            + " | "
            + df["context_event_3"].astype(str)
            + " | g="
            + df["gap_bin"].astype(str)
        )
    return (
        df["context_event_1"].astype(str)
        + " | "
        + df["context_event_2"].astype(str)
        + " | "
        + df["context_event_3"].astype(str)
    )


def _plot_heatmap(
    mat: pd.DataFrame,
    *,
    title: str,
    out_png: Path,
    cbar_label: str,
    x_label: str,
    y_label: str,
) -> None:
    n_rows, n_cols = mat.shape
    # Heuristic sizing: keep readable but not absurd.
    width = float(min(22.0, max(8.0, 0.45 * n_cols + 4.0)))
    height = float(min(18.0, max(6.0, 0.35 * n_rows + 2.5)))

    fig, ax = plt.subplots(figsize=(width, height))
    im = ax.imshow(mat.values, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(list(mat.columns), rotation=90, fontsize=7)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(list(mat.index), fontsize=7)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _plot_context_bars(
    df_top: pd.DataFrame,
    *,
    ctx_cols: Sequence[str],
    outdir: Path,
    top_n: int,
) -> None:
    _ensure_dir(outdir)

    df2 = df_top.copy()
    df2["ctx_label"] = _make_context_label(df2, ctx_cols)

    # pick a handful of most frequent contexts
    ctx_totals = (
        df2.groupby("ctx_label", as_index=False)["context_total"].max().sort_values("context_total", ascending=False)
    )
    chosen = ctx_totals.head(3)["ctx_label"].tolist()

    for ctx_label in chosen:
        g = df2[df2["ctx_label"] == ctx_label].sort_values("probability", ascending=False).head(int(top_n))
        if g.empty:
            continue

        fig, ax = plt.subplots(figsize=(10.0, 0.45 * len(g) + 2.0))
        ax.barh(g["next_event"].astype(str).tolist()[::-1], g["probability"].astype(float).tolist()[::-1])
        ax.set_title(f"Top next events\n{ctx_label}")
        ax.set_xlabel("P(next | context)")
        fig.tight_layout()

        safe = (
            ctx_label.replace("/", "_")
            .replace("\\", "_")
            .replace(":", "_")
            .replace("*", "_")
            .replace("?", "_")
            .replace('"', "_")
            .replace("<", "_")
            .replace(">", "_")
            .replace("|", "_")
        )
        fig.savefig(outdir / f"context_bar_{safe[:120]}.png", dpi=200)
        plt.close(fig)


def _top_context_slice_view(
    df: pd.DataFrame,
    *,
    outdir: Path,
    top_contexts: int,
    top_next_per_context: int,
    max_next_events: int,
) -> None:
    _ensure_dir(outdir)

    ctx_cols = _context_cols(df)
    # Context list by frequency
    ctx_totals = (
        df.groupby(ctx_cols, as_index=False)["context_total"].max().sort_values("context_total", ascending=False)
    )
    top_ctx = ctx_totals.head(int(top_contexts))

    df_top = df.merge(top_ctx[ctx_cols], on=list(ctx_cols), how="inner")

    # Keep only top next events per context by probability
    df_top = df_top.copy()
    df_top["_rank"] = df_top.groupby(ctx_cols)["probability"].rank(ascending=False, method="first")
    df_top = df_top[df_top["_rank"] <= int(top_next_per_context)].drop(columns=["_rank"])

    # Choose a bounded next-event set for the heatmap
    next_rank = (
        df_top.groupby("next_event", as_index=False)["count"].sum().sort_values("count", ascending=False)
    )
    keep_next = next_rank.head(int(max_next_events))["next_event"].tolist()
    df_top = df_top[df_top["next_event"].isin(keep_next)]

    df_top["ctx_label"] = _make_context_label(df_top, ctx_cols)

    mat = df_top.pivot_table(
        index="ctx_label",
        columns="next_event",
        values="probability",
        aggfunc="max",
        fill_value=0.0,
    )

    # Make ordering stable: contexts by frequency, next by overall counts
    ctx_order = (
        df_top.groupby("ctx_label", as_index=False)["context_total"].max().sort_values("context_total", ascending=False)
    )
    mat = mat.reindex(index=ctx_order["ctx_label"].tolist())

    next_order = next_rank[next_rank["next_event"].isin(mat.columns)]["next_event"].tolist()
    mat = mat.reindex(columns=next_order)

    mat.to_csv(outdir / "top_context_slices_heatmap.csv")
    _plot_heatmap(
        mat,
        title="Top context slices (3rd-order + optional gap bin)",
        out_png=outdir / "top_context_slices_heatmap.png",
        cbar_label="P(next | context)",
        x_label="next_event",
        y_label="context",
    )

    _plot_context_bars(df_top, ctx_cols=ctx_cols, outdir=outdir / "bars", top_n=min(15, max_next_events))


def _collapsed_first_order_view(
    df: pd.DataFrame,
    *,
    outdir: Path,
    top_last_events: int,
    top_next_events: int,
    top_edges_per_source: int,
) -> None:
    _ensure_dir(outdir)

    # Collapse raw counts to a 1st-order transition matrix based on the last event in the context.
    collapsed = (
        df.groupby(["context_event_3", "next_event"], as_index=False)["count"].sum().rename(
            columns={"context_event_3": "source", "next_event": "target", "count": "count"}
        )
    )
    totals = collapsed.groupby("source", as_index=False)["count"].sum().rename(columns={"count": "total"})
    collapsed = collapsed.merge(totals, on="source", how="left")
    collapsed["probability"] = np.where(collapsed["total"] > 0, collapsed["count"] / collapsed["total"], 0.0)

    # Select top sources
    top_sources = totals.sort_values("total", ascending=False).head(int(top_last_events))["source"].tolist()
    collapsed2 = collapsed[collapsed["source"].isin(top_sources)].copy()

    # Select top targets among those sources
    target_totals = (
        collapsed2.groupby("target", as_index=False)["count"].sum().sort_values("count", ascending=False)
    )
    top_targets = target_totals.head(int(top_next_events))["target"].tolist()
    collapsed2 = collapsed2[collapsed2["target"].isin(top_targets)]

    mat = collapsed2.pivot_table(
        index="source",
        columns="target",
        values="probability",
        aggfunc="sum",
        fill_value=0.0,
    )

    # Order rows/cols
    mat = mat.reindex(index=[s for s in top_sources if s in mat.index])
    mat = mat.reindex(columns=[t for t in top_targets if t in mat.columns])

    mat.to_csv(outdir / "collapsed_first_order_heatmap.csv")
    _plot_heatmap(
        mat,
        title="Collapsed 1st-order transitions (marginalized over history)",
        out_png=outdir / "collapsed_first_order_heatmap.png",
        cbar_label="P(target | source)",
        x_label="next_event",
        y_label="last_event (source)",
    )

    # Edge list for graph tools
    collapsed2["rank"] = collapsed2.groupby("source")["probability"].rank(ascending=False, method="first")
    edges = collapsed2[collapsed2["rank"] <= int(top_edges_per_source)].drop(columns=["rank"])
    edges = edges.sort_values(["source", "probability"], ascending=[True, False])
    edges.to_csv(outdir / "collapsed_first_order_edges.csv", index=False)


def _plot_gap_bin_distribution(df: pd.DataFrame, *, out_png: Path) -> None:
    if "gap_bin" not in df.columns:
        return
    gb = (
        df.groupby("gap_bin", as_index=False)["count"]
        .sum()
        .sort_values("gap_bin", ascending=True)
        .rename(columns={"count": "n_transitions"})
    )
    if gb.empty:
        return

    fig, ax = plt.subplots(figsize=(10.0, 4.5))
    ax.bar(gb["gap_bin"].astype(int).tolist(), gb["n_transitions"].astype(float).tolist())
    ax.set_title("Gap-bin distribution (how much data per bin)")
    ax.set_xlabel("gap_bin")
    ax.set_ylabel("# transitions")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _parse_int_csv(s: str) -> List[int]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    return [int(p) for p in parts]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Create presentation-friendly Markov-3 visualizations")
    ap.add_argument(
        "--transitions-csv",
        type=str,
        default="outputs/markov3_transitions.csv",
        help="Path to transitions CSV (from markov3_predict.py or semimarkov3.py).",
    )
    ap.add_argument(
        "--outdir",
        type=str,
        default="outputs/markov3_presentation",
        help="Output directory for CSVs and PNGs.",
    )

    ap.add_argument("--top-contexts", type=int, default=25)
    ap.add_argument("--top-next-per-context", type=int, default=10)
    ap.add_argument("--max-next-events", type=int, default=25)

    ap.add_argument("--top-last-events", type=int, default=25)
    ap.add_argument("--top-next-events", type=int, default=25)
    ap.add_argument("--top-edges-per-source", type=int, default=5)

    ap.add_argument(
        "--gap-bins",
        type=str,
        default="",
        help=(
            "Optional comma-separated list of gap_bin values to generate per-bin collapsed views for. "
            "If omitted and gap_bin exists, uses the most frequent bins."
        ),
    )
    ap.add_argument(
        "--top-gap-bins",
        type=int,
        default=3,
        help="When --gap-bins is omitted, generate per-bin views for this many most frequent bins.",
    )

    return ap.parse_args()


def main() -> None:
    args = parse_args()

    transitions_csv = Path(str(args.transitions_csv))
    outdir = Path(str(args.outdir))
    _ensure_dir(outdir)

    df = _read_transitions(transitions_csv)

    # View 1: Top context slices (high-order)
    _top_context_slice_view(
        df,
        outdir=outdir / "top_context_slices",
        top_contexts=int(args.top_contexts),
        top_next_per_context=int(args.top_next_per_context),
        max_next_events=int(args.max_next_events),
    )

    # View 2: Collapsed first-order transitions
    _collapsed_first_order_view(
        df,
        outdir=outdir / "collapsed_first_order",
        top_last_events=int(args.top_last_events),
        top_next_events=int(args.top_next_events),
        top_edges_per_source=int(args.top_edges_per_source),
    )

    # Optional: per-gap-bin collapsed views (useful when bins are many)
    if "gap_bin" in df.columns:
        _plot_gap_bin_distribution(df, out_png=outdir / "gap_bin_distribution.png")

        if str(args.gap_bins).strip():
            bins = _parse_int_csv(str(args.gap_bins))
        else:
            gb = df.groupby("gap_bin", as_index=False)["count"].sum().sort_values("count", ascending=False)
            bins = gb.head(int(args.top_gap_bins))["gap_bin"].astype(int).tolist()

        per_bin_root = outdir / "collapsed_first_order_by_gap"
        for g in bins:
            df_g = df[df["gap_bin"].astype(int) == int(g)].copy()
            if df_g.empty:
                continue
            _collapsed_first_order_view(
                df_g,
                outdir=per_bin_root / f"gap_{int(g)}",
                top_last_events=int(args.top_last_events),
                top_next_events=int(args.top_next_events),
                top_edges_per_source=int(args.top_edges_per_source),
            )

    print(f"Wrote presentation outputs to: {outdir}")


if __name__ == "__main__":
    main()
