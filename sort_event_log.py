from __future__ import annotations

"""External sort + optional dedupe for large event-log CSVs.

Writes a normalized, chronologically ordered CSV with columns:
    user_id,event_time,event_name

This is intended for very large inputs that cannot be fully loaded into memory.
It:
  1) Reads the input in chunks
  2) Normalizes columns via preprocessing.normalize_event_log_columns
  3) Parses timestamps, sorts each chunk by (user_id, event_time, event_name)
  4) Writes sorted chunk files
  5) Merges chunk files via a k-way merge into the final sorted output

Dedupe options:
  - exact: drop identical (user_id,event_time,event_name) duplicates

Example:
  python sort_event_log.py --input data/dat_train1.csv --output data/dat_train1_sorted.csv --chunksize 500000 --dedupe exact
"""

import argparse
import csv
import heapq
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Iterator, Optional, Tuple

import pandas as pd

from preprocessing import normalize_event_log_columns


@dataclass(order=True)
class _MergeItem:
    key: Tuple[str, str, str]
    user_id: str
    event_time: str
    event_name: str
    file_idx: int


def _format_event_time(ts: pd.Series) -> pd.Series:
    # Fixed-width ISO-like string so lexicographic sort matches chronological.
    # Keep microseconds for stable ordering.
    return ts.dt.strftime("%Y-%m-%dT%H:%M:%S.%f")


def _iter_rows(reader: csv.reader) -> Iterator[Tuple[str, str, str]]:
    for row in reader:
        if not row:
            continue
        if len(row) < 3:
            continue
        yield str(row[0]), str(row[1]), str(row[2])


def _write_sorted_chunk(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def _kway_merge(
    *,
    chunk_paths: list[Path],
    output_path: Path,
    dedupe: str,
) -> None:
    files: list[IO[str]] = []
    readers: list[csv.reader] = []

    try:
        for p in chunk_paths:
            f = p.open("r", encoding="utf-8", newline="")
            files.append(f)
            r = csv.reader(f)
            readers.append(r)
            # skip header
            next(r, None)

        heap: list[_MergeItem] = []
        for i, r in enumerate(readers):
            try:
                user_id, event_time, event_name = next(_iter_rows(r))
            except StopIteration:
                continue
            heapq.heappush(
                heap,
                _MergeItem(
                    key=(user_id, event_time, event_name),
                    user_id=user_id,
                    event_time=event_time,
                    event_name=event_name,
                    file_idx=i,
                ),
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as out_f:
            w = csv.writer(out_f)
            w.writerow(["user_id", "event_time", "event_name"])

            prev: Optional[Tuple[str, str, str]] = None

            while heap:
                item = heapq.heappop(heap)
                cur = (item.user_id, item.event_time, item.event_name)

                if dedupe == "exact" and prev is not None and cur == prev:
                    pass
                else:
                    w.writerow([item.user_id, item.event_time, item.event_name])
                    prev = cur

                # Advance this file
                r = readers[item.file_idx]
                try:
                    user_id, event_time, event_name = next(_iter_rows(r))
                    heapq.heappush(
                        heap,
                        _MergeItem(
                            key=(user_id, event_time, event_name),
                            user_id=user_id,
                            event_time=event_time,
                            event_name=event_name,
                            file_idx=item.file_idx,
                        ),
                    )
                except StopIteration:
                    continue
    finally:
        for f in files:
            try:
                f.close()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="External sort a large event-log CSV by (id, timestamp).")
    p.add_argument("--input", required=True, help="Input CSV path")
    p.add_argument("--output", required=True, help="Output sorted CSV path")
    p.add_argument("--chunksize", type=int, default=500_000, help="Rows per chunk to sort in memory")
    p.add_argument(
        "--dedupe",
        type=str,
        default="none",
        choices=["none", "exact"],
        help="Drop duplicate rows during final merge: exact=(user_id,event_time,event_name)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    chunksize = int(args.chunksize)

    if not input_path.exists():
        raise FileNotFoundError(str(input_path))

    temp_dir = Path(tempfile.mkdtemp(prefix="event_sort_"))
    chunk_paths: list[Path] = []

    try:
        reader = pd.read_csv(input_path, chunksize=chunksize, low_memory=False)
        for idx, chunk in enumerate(reader):
            normalized = normalize_event_log_columns(chunk)
            if normalized.empty:
                continue

            normalized["event_time"] = pd.to_datetime(normalized["event_time"], errors="coerce")
            normalized = normalized.dropna(subset=["event_time", "user_id", "event_name"])
            if normalized.empty:
                continue

            normalized["user_id"] = normalized["user_id"].astype(str)
            normalized["event_name"] = normalized["event_name"].astype(str)
            normalized["event_time"] = _format_event_time(normalized["event_time"])

            normalized = normalized.sort_values(["user_id", "event_time", "event_name"], kind="mergesort")

            chunk_path = temp_dir / f"chunk_{idx:05d}.csv"
            _write_sorted_chunk(normalized[["user_id", "event_time", "event_name"]], chunk_path)
            chunk_paths.append(chunk_path)

        if not chunk_paths:
            raise ValueError("No valid rows found to sort")

        _kway_merge(chunk_paths=chunk_paths, output_path=output_path, dedupe=str(args.dedupe))
    finally:
        # Best-effort cleanup of temp chunk files.
        for p in chunk_paths:
            try:
                p.unlink(missing_ok=True)  # py3.8+ on Windows supports missing_ok
            except Exception:
                pass
        try:
            os.rmdir(temp_dir)
        except Exception:
            pass


if __name__ == "__main__":
    main()
