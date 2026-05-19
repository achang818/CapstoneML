from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch
import yaml

from data_loader import create_inference_loader
from model import LSTMClassifier
from preprocessing import OngoingJourneyRecord, PreparedData, prepare_from_event_log


def _load_yaml_config(path: Path) -> Dict[str, Any]:
	with path.open("r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f)
	if not isinstance(cfg, dict):
		raise ValueError(f"Config at {path} must parse to a dict.")
	return cfg


def _parse_positions(raw: str, *, base_len: int) -> List[int]:
	"""Parse comma-separated positions.

	Supported values:
	- integers (e.g. 0, 5)
	- 'last' meaning append (position == base_len)

	Positions are validated against [0, base_len].
	"""
	out: List[int] = []
	for token in [t.strip().lower() for t in raw.split(",") if t.strip()]:
		if token == "last":
			pos = int(base_len)
		else:
			pos = int(token)
		if pos < 0 or pos > base_len:
			raise ValueError(f"Invalid position {pos}; must be between 0 and {base_len}.")
		out.append(pos)
	return out


def _find_journey(prepared: PreparedData, journey_id: str) -> Tuple[OngoingJourneyRecord, str]:
	target = str(journey_id)

	for record in prepared.records:
		if str(record.user_id) == target:
			return (
				OngoingJourneyRecord(
					user_id=record.user_id,
					event_ids=list(record.event_ids),
					event_times=list(record.event_times),
					journey_end_time=record.journey_end_time,
				),
				"finished",
			)

	for record in prepared.ongoing_records:
		if str(record.user_id) == target:
			return record, "ongoing"

	raise ValueError(
		f"Journey ID '{journey_id}' not found. This script matches against preprocessing-normalized user_id."
	)


def _insert_event_with_time(
	*,
	event_ids: List[int],
	event_times: List[Any],
	pos: int,
	event_id: int,
) -> Tuple[List[int], List[Any]]:
	if len(event_times) == 0:
		raise ValueError("Cannot insert promotion into an empty journey.")
	if pos < 0 or pos > len(event_ids):
		raise ValueError(f"pos out of range: {pos} for length {len(event_ids)}")

	# Choose a timestamp that keeps the sequence monotonic.
	if pos == 0:
		new_time = event_times[0] - (event_times[1] - event_times[0]) / 2 if len(event_times) > 1 else event_times[0]  # type: ignore[operator]
	elif pos == len(event_times):
		new_time = event_times[-1] + (event_times[-1] - event_times[-2]) / 2 if len(event_times) > 1 else event_times[-1]  # type: ignore[operator]
	else:
		prev_t = event_times[pos - 1]
		next_t = event_times[pos]
		new_time = prev_t + (next_t - prev_t) / 2  # type: ignore[operator]

	new_ids = list(event_ids)
	new_times = list(event_times)
	new_ids.insert(pos, int(event_id))
	new_times.insert(pos, new_time)
	return new_ids, new_times


def _remove_event_occurrences(
	*,
	event_ids: Sequence[int],
	event_times: Sequence[Any],
	event_id: int,
) -> Tuple[List[int], List[Any]]:
	kept_ids: List[int] = []
	kept_times: List[Any] = []
	for eid, ts in zip(event_ids, event_times):
		if int(eid) == int(event_id):
			continue
		kept_ids.append(int(eid))
		kept_times.append(ts)
	return kept_ids, kept_times


def _score_success_probability(
	*,
	model: LSTMClassifier,
	record: OngoingJourneyRecord,
	max_gap_hours: float,
) -> float:
	loader = create_inference_loader([record], batch_size=1, max_gap_hours=max_gap_hours, num_workers=0)
	device = next(model.parameters()).device
	model.eval()

	with torch.no_grad():
		for x_batch, time_batch, summary_batch, lengths_batch, *_ in loader:
			x_batch = x_batch.to(device)
			time_batch = time_batch.to(device)
			summary_batch = summary_batch.to(device)
			lengths_batch = lengths_batch.to(device)
			logits = model(x_batch, time_batch, summary_batch, lengths=lengths_batch)
			probs = torch.softmax(logits, dim=1)
			return float(probs[0, 1].item())

	raise RuntimeError("Inference loader produced no batches.")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=(
			"Score a journey with the saved LSTM model and optionally run counterfactuals by moving/inserting "
			"promotion_created events at different positions."
		)
	)
	parser.add_argument("journey_id", type=str, help="Journey ID / user_id to score.")
	parser.add_argument(
		"--config",
		type=str,
		default="configs/train_config.yaml",
		help="Path to YAML config (used for data paths and max_gap_hours).",
	)
	parser.add_argument(
		"--checkpoint",
		type=str,
		default="artifacts/lstm_model.pt",
		help="Path to the saved LSTM checkpoint (from torch.save).",
	)
	parser.add_argument(
		"--promo-event",
		type=str,
		default="promotion_created",
		help="Event name to treat as the promotion event.",
	)
	parser.add_argument(
		"--promo-positions",
		type=str,
		default="",
		help=(
			"Comma-separated insertion positions for promotions (e.g. '0,5,last'). "
			"Each position inserts one promotion; provide multiple positions to add multiple promotions."
		),
	)
	parser.add_argument(
		"--keep-existing-promotions",
		action="store_true",
		help="If set, do not remove existing promotion events before inserting new ones.",
	)
	parser.add_argument(
		"--sweep",
		action="store_true",
		help=(
			"If set, runs a sweep that inserts a single promotion at every possible position (after removing existing promotions unless --keep-existing-promotions)."
		),
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	cfg = _load_yaml_config(Path(args.config))
	data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}

	prepared = prepare_from_event_log(
		event_log_path=str(data_cfg.get("event_log_path", "data/dat_train1.csv")),
		event_definitions_path=str(data_cfg.get("event_definitions_path", "event_definitions.csv")),
		max_len=int(data_cfg.get("max_len", 30)),
		success_event=str(data_cfg.get("success_event", "order_shipped")),
		inactivity_days_for_unsuccessful=int(data_cfg.get("inactivity_days_for_unsuccessful", 60)),
		exclude_ongoing_from_training=bool(data_cfg.get("exclude_ongoing_from_training", True)),
		preprocess_n_jobs=int(data_cfg.get("preprocess_n_jobs", 1)),
		cache_enabled=bool(data_cfg.get("cache_enabled", True)),
		cache_path=str(data_cfg.get("cache_path", "data/cache/prepared_data.pkl")),
	)

	base_record, record_kind = _find_journey(prepared, args.journey_id)

	checkpoint = torch.load(Path(args.checkpoint), map_location="cpu")
	if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint or "model_kwargs" not in checkpoint:
		raise ValueError(
			"Checkpoint does not look like the expected dict format. Expected keys: model_state_dict, model_kwargs (and optionally vocab)."
		)

	ckpt_vocab = checkpoint.get("vocab")
	if isinstance(ckpt_vocab, dict) and ckpt_vocab != prepared.vocab:
		raise ValueError(
			"Checkpoint vocab does not match the vocab built from your current event_definitions.csv. "
			"Re-run with the same definitions used during training, or retrain the model."
		)

	model = LSTMClassifier(**checkpoint["model_kwargs"])
	model.load_state_dict(checkpoint["model_state_dict"])
	model.eval()

	max_gap_hours = float(data_cfg.get("time_feature_max_gap_hours", 1440))

	promo_name = str(args.promo_event)
	unk_id = int(prepared.vocab.get("<UNK>", 1))
	promo_id = int(prepared.vocab.get(promo_name, unk_id))
	if promo_name not in prepared.vocab:
		print(
			f"WARNING: '{promo_name}' is not in event_definitions.csv, so it is encoded as <UNK> (id={unk_id}). "
			"If other unknown events exist, this will not isolate promotion effects."
		)

	baseline_p = _score_success_probability(model=model, record=base_record, max_gap_hours=max_gap_hours)
	baseline_promo_count = sum(1 for eid in base_record.event_ids if int(eid) == promo_id)

	print(f"journey_id: {args.journey_id}")
	print(f"journey_kind: {record_kind}")
	print(f"baseline_p_successful: {baseline_p:.6f}")
	print(f"baseline_promotion_event_id: {promo_id}")
	print(f"baseline_promotion_count: {baseline_promo_count}")

	if not args.sweep and not args.promo_positions:
		return

	# Base sequence for counterfactual edits.
	ids0 = list(base_record.event_ids)
	times0 = list(base_record.event_times)
	if not args.keep_existing_promotions:
		ids0, times0 = _remove_event_occurrences(event_ids=ids0, event_times=times0, event_id=promo_id)

	if args.sweep:
		base_len = len(ids0)
		print("\nSWEEP (single promotion insertion)")
		for pos in range(base_len + 1):
			ids, times = _insert_event_with_time(event_ids=ids0, event_times=times0, pos=pos, event_id=promo_id)
			cf_record = replace(
				base_record,
				event_ids=ids,
				event_times=times,
				journey_end_time=times[-1],
			)
			p = _score_success_probability(model=model, record=cf_record, max_gap_hours=max_gap_hours)
			print(f"pos={pos}\tp_successful={p:.6f}")
		return

	# Specific positions: insert one promotion per provided position (supports adding multiple promotions).
	base_len = len(ids0)
	positions = _parse_positions(args.promo_positions, base_len=base_len)
	ids = ids0
	times = times0
	for pos in positions:
		ids, times = _insert_event_with_time(event_ids=ids, event_times=times, pos=pos, event_id=promo_id)

	cf_record = replace(
		base_record,
		event_ids=ids,
		event_times=times,
		journey_end_time=times[-1],
	)
	p_cf = _score_success_probability(model=model, record=cf_record, max_gap_hours=max_gap_hours)
	print("\nCOUNTERFACTUAL")
	print(f"inserted_positions: {positions}")
	print(f"counterfactual_p_successful: {p_cf:.6f}")


if __name__ == "__main__":
	main()

