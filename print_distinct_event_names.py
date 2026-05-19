from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Set

import pandas as pd


def _iter_event_names(csv_path: Path, *, chunksize: int) -> Iterable[pd.Series]:
    # Read only the event_name column if possible.
    # Many exports include extra columns; on_bad_lines='skip' keeps it resilient.
    for chunk in pd.read_csv(
        csv_path,
        chunksize=chunksize,
        low_memory=False,
        on_bad_lines="skip",
    ):
        if "event_name" in chunk.columns:
            yield chunk["event_name"]
        elif "event" in chunk.columns:
            yield chunk["event"]
        else:
            raise ValueError(
                f"Could not find an event name column. Found columns: {list(chunk.columns)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print all distinct event names from an event log CSV."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="data/dat_train1.csv",
        help="Path to the event log CSV.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=200_000,
        help="Rows per chunk (increase for speed, decrease for lower memory).",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    unique: Set[str] = set()
    for series in _iter_event_names(csv_path, chunksize=int(args.chunksize)):
        # Normalize and dedupe
        values = series.dropna().astype(str).str.strip()
        unique.update(values.tolist())

    names = sorted(unique)
    print(f"unique_event_names: {len(names)}")
    for name in names:
        print(name)


if __name__ == "__main__":
    main()
