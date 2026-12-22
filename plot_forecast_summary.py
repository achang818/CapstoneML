from __future__ import annotations

"""Plot summary visuals for shipped-order forecasts.

Uses saved model outputs only:
- outputs/ongoing_predictions.csv
- outputs/ongoing_predictions_markov3.csv

Creates:
- probability histograms for both models
- bar chart comparing expected shipped orders (sum of probabilities)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))
    df = pd.read_csv(path)
    if "order_shipped" not in df.columns:
        raise ValueError(f"{path} is missing an order_shipped column")
    df["order_shipped"] = pd.to_numeric(df["order_shipped"], errors="coerce").fillna(0.0).astype(float)
    return df


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot shipped-order forecast summary visuals")
    ap.add_argument("--lstm-csv", type=str, default="outputs/ongoing_predictions.csv")
    ap.add_argument("--markov-csv", type=str, default="outputs/ongoing_predictions_markov3.csv")
    ap.add_argument("--outdir", type=str, default="outputs/forecast_summary")
    ap.add_argument("--bins", type=int, default=40)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(str(args.outdir))
    _ensure_dir(outdir)

    lstm = _read(Path(str(args.lstm_csv)))
    markov = _read(Path(str(args.markov_csv)))

    # Histogram of prediction distributions
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(lstm["order_shipped"], bins=int(args.bins), alpha=0.6, label=f"LSTM (n={len(lstm)})", color="#2E7D32")
    ax.hist(markov["order_shipped"], bins=int(args.bins), alpha=0.6, label=f"Markov-3 (n={len(markov)})", color="#1565C0")
    ax.set_xlabel("Predicted P(order shipped)")
    ax.set_ylabel("# ongoing journeys")
    ax.set_title("Forecast distribution for ongoing journeys")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "forecast_probability_histogram.png", dpi=200)
    plt.close(fig)

    # Expected shipped count comparison
    summary = pd.DataFrame(
        [
            {
                "model": "LSTM",
                "n_ongoing": int(len(lstm)),
                "expected_shipped": float(lstm["order_shipped"].sum()),
                "mean_p": float(lstm["order_shipped"].mean()),
            },
            {
                "model": "Markov-3",
                "n_ongoing": int(len(markov)),
                "expected_shipped": float(markov["order_shipped"].sum()),
                "mean_p": float(markov["order_shipped"].mean()),
            },
        ]
    )
    summary.to_csv(outdir / "forecast_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(summary["model"], summary["expected_shipped"], color=["#2E7D32", "#1565C0"], alpha=0.9)
    ax.set_ylabel("Expected # of shipped orders")
    ax.set_title("Expected shipped orders among ongoing journeys")
    for i, v in enumerate(summary["expected_shipped"]):
        ax.text(i, float(v) + max(summary["expected_shipped"]) * 0.01, f"{float(v):,.1f}", ha="center")
    fig.tight_layout()
    fig.savefig(outdir / "expected_shipped_comparison.png", dpi=200)
    plt.close(fig)

    print(f"Wrote: {outdir / 'forecast_probability_histogram.png'}")
    print(f"Wrote: {outdir / 'expected_shipped_comparison.png'}")
    print(f"Wrote: {outdir / 'forecast_summary.csv'}")


if __name__ == "__main__":
    main()
