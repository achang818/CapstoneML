from __future__ import annotations

"""Create presentation visuals from top_predictive_contexts*.csv.

This script is intentionally simple and slide-oriented:
- Deduplicates contexts by (ctx1, ctx2, ctx3) ignoring gap_bin
- Optionally excludes contexts containing <PAD>
- Aggregates across gap bins with a support-weighted mean p_success
- Selects top-K and bottom-K distinct contexts
- Saves bar charts + the selected rows as CSV

Example
-------
python plot_predictive_contexts.py \
  --input-csv outputs/top_predictive_contexts_no_gap8.csv \
  --outdir outputs/predictive_context_visuals \
  --k 10
"""

import argparse
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


AggMode = Literal["weighted_mean", "max", "min"]


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))
    df = pd.read_csv(path)

    required = {"ctx1", "ctx2", "ctx3", "support", "p_success"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for c in ["ctx1", "ctx2", "ctx3"]:
        df[c] = df[c].astype(str)

    df["support"] = pd.to_numeric(df["support"], errors="coerce").fillna(0).astype(int)
    df["p_success"] = pd.to_numeric(df["p_success"], errors="coerce").fillna(0.0).astype(float)

    return df


def _aggregate(df: pd.DataFrame, *, agg: AggMode) -> pd.DataFrame:
    key_cols = ["ctx1", "ctx2", "ctx3"]

    if agg == "weighted_mean":
        g = df.groupby(key_cols, as_index=False)
        out = g.apply(
            lambda x: pd.Series(
                {
                    "support": int(x["support"].sum()),
                    "p_success": float(
                        (x["p_success"].to_numpy(dtype=np.float64) * x["support"].to_numpy(dtype=np.float64)).sum()
                        / max(1.0, float(x["support"].sum()))
                    ),
                    "gap_bins": int(x["gap_bin"].nunique()) if "gap_bin" in x.columns else 1,
                }
            ),
            include_groups=False,
        ).reset_index()
        return out

    if agg == "max":
        out = (
            df.groupby(key_cols, as_index=False)
            .agg(
                support=("support", "sum"),
                p_success=("p_success", "max"),
                gap_bins=("gap_bin", "nunique") if "gap_bin" in df.columns else ("p_success", "size"),
            )
            .copy()
        )
        out["gap_bins"] = out["gap_bins"].astype(int)
        return out

    if agg == "min":
        out = (
            df.groupby(key_cols, as_index=False)
            .agg(
                support=("support", "sum"),
                p_success=("p_success", "min"),
                gap_bins=("gap_bin", "nunique") if "gap_bin" in df.columns else ("p_success", "size"),
            )
            .copy()
        )
        out["gap_bins"] = out["gap_bins"].astype(int)
        return out

    raise ValueError(f"Unknown agg: {agg}")


def _fmt_ctx_row(r: pd.Series) -> str:
    a = str(r["ctx1"])
    b = str(r["ctx2"])
    c = str(r["ctx3"])
    return f"{a} → {b} → {c}"


def _barh(
    df: pd.DataFrame,
    *,
    title: str,
    out_png: Path,
    color: str,
) -> None:
    labels = [_fmt_ctx_row(r) for _, r in df.iterrows()]
    values = df["p_success"].to_numpy(dtype=np.float64)
    supports = df["support"].to_numpy(dtype=np.int64)

    # Reverse for top-to-bottom reading
    labels = labels[::-1]
    values = values[::-1]
    supports = supports[::-1]

    fig_h = float(max(4.0, 0.55 * len(labels) + 1.5))
    fig, ax = plt.subplots(figsize=(13.0, fig_h))

    ax.barh(range(len(labels)), values, color=color, alpha=0.9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    vmax = float(np.max(values)) if values.size else 1.0
    # If everything is tiny (e.g., "failure" contexts), zoom the axis so differences are visible.
    if vmax <= 0.12:
        ax.set_xlim(0.0, float(min(1.0, max(0.02, 1.2 * vmax))))
    else:
        ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("P(success within K | context) (aggregated across gap bins)")
    ax.set_title(title)

    # Annotate support on the right
    x_right = ax.get_xlim()[1]
    for i, (v, s) in enumerate(zip(values, supports)):
        ax.text(min(x_right, float(v) + 0.02 * x_right), i, f"n={int(s)}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot top/bottom predictive contexts")
    ap.add_argument("--input-csv", type=str, default="outputs/top_predictive_contexts_no_gap8.csv")
    ap.add_argument("--outdir", type=str, default="outputs/predictive_context_visuals")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-support", type=int, default=200)
    ap.add_argument("--exclude-pad", action="store_true", default=True)
    ap.add_argument(
        "--agg",
        type=str,
        default="weighted_mean",
        choices=["weighted_mean", "max", "min"],
        help="How to aggregate p_success across gap bins for the same (ctx1,ctx2,ctx3).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    input_csv = Path(str(args.input_csv))
    outdir = Path(str(args.outdir))
    _ensure_dir(outdir)

    df = _read(input_csv)

    # Filter obvious junk
    df = df[df["support"] >= int(args.min_support)].copy()

    if bool(args.exclude_pad):
        mask_pad = (
            (df["ctx1"] == "<PAD>")
            | (df["ctx2"] == "<PAD>")
            | (df["ctx3"] == "<PAD>")
        )
        df = df[~mask_pad].copy()

    if df.empty:
        raise ValueError("No rows left after filtering. Try lowering --min-support or disabling --exclude-pad.")

    df_agg = _aggregate(df, agg=str(args.agg))

    # Select top/bottom K distinct contexts
    df_sorted = df_agg.sort_values(["p_success", "support"], ascending=[False, False]).reset_index(drop=True)
    top = df_sorted.head(int(args.k)).copy()

    df_sorted2 = df_agg.sort_values(["p_success", "support"], ascending=[True, False]).reset_index(drop=True)
    bottom = df_sorted2.head(int(args.k)).copy()

    # Write selected rows
    top.to_csv(outdir / "top_contexts.csv", index=False)
    bottom.to_csv(outdir / "bottom_contexts.csv", index=False)

    # Plots
    _barh(
        top,
        title=f"Top {int(args.k)} most success-predictive contexts",
        out_png=outdir / "top_contexts.png",
        color="#2E7D32",  # matplotlib default-ish green; ok for a standalone plot
    )
    _barh(
        bottom,
        title=f"Top {int(args.k)} most failure-predictive contexts (lowest success probability)",
        out_png=outdir / "bottom_contexts.png",
        color="#C62828",  # red
    )

    print(f"Wrote: {outdir / 'top_contexts.png'}")
    print(f"Wrote: {outdir / 'bottom_contexts.png'}")
    print(f"Wrote: {outdir / 'top_contexts.csv'}")
    print(f"Wrote: {outdir / 'bottom_contexts.csv'}")


if __name__ == "__main__":
    main()
