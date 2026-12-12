#!/usr/bin/env python3
"""Build aligned samples and causal forecast windows for DeepSense6G S31-S34.

Usage:
  python prepare_deepsense_dataset.py <dataset-root> <output-directory>

The dataset root must contain scenario31_dev.csv ... scenario34_dev.csv and
Scenario31/ ... Scenario34/ directories. Uses only the Python standard library.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_ROOT = Path(r"C:/Users/Abdelrahman/Desktop")
DEFAULT_OUTPUT = Path(r"C:/Users/Abdelrahman/Documents/Codex/2026-12-12/su/outputs")
SCENARIOS = (31, 32, 33, 34)
HISTORY_LENGTH = 5
HORIZONS = (1, 5)
EARTH_RADIUS_M = 6_378_137.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def relative_path(value: str) -> str:
    return value.removeprefix("./").replace("\\", "/")


def parse_timestamp(value: str) -> float:
    # Dataset format: HH:MM:SS-ffffff. Return seconds since midnight.
    hour, minute, rest = value.split(":")
    second, micros = rest.split("-", 1)
    return int(hour) * 3600 + int(minute) * 60 + int(second) + int(micros.ljust(6, "0")) / 1e6


def enu_from_lat_lon(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    """Local tangent-plane approximation suitable for these short V2I routes."""
    to_rad = math.pi / 180.0
    east = EARTH_RADIUS_M * math.cos(lat0 * to_rad) * (lon - lon0) * to_rad
    north = EARTH_RADIUS_M * (lat - lat0) * to_rad
    return east, north


def make_split_manifest(rows_by_scenario: dict[int, list[dict[str, str]]]) -> list[dict[str, str]]:
    manifest: list[dict[str, str]] = []
    for scenario in SCENARIOS:
        ids = sorted({str(r["seq_index"]) for r in rows_by_scenario[scenario]})
        ranked = sorted(
            ids,
            key=lambda seq: hashlib.sha256(f"seed42|{scenario}|{seq}".encode()).hexdigest(),
        )
        if scenario == 31:
            manifest.extend(
                {
                    "scenario": str(scenario),
                    "seq_index": seq,
                    "within_domain_split": "cross_domain_only",
                    "zero_shot_transfer_split": "test_zero_shot",
                }
                for seq in ranked
            )
            continue

        n_train = math.floor(0.70 * len(ranked))
        n_validation = math.floor(0.15 * len(ranked))
        for i, seq in enumerate(ranked):
            within = "train" if i < n_train else "validation" if i < n_train + n_validation else "test"
            transfer = "excluded_from_transfer" if within == "test" else within
            manifest.append(
                {
                    "scenario": str(scenario),
                    "seq_index": seq,
                    "within_domain_split": within,
                    "zero_shot_transfer_split": transfer,
                }
            )
    return manifest


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            f.write("\n")


def main(dataset_root: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_rows = {
        scenario: read_csv(dataset_root / f"scenario{scenario}_dev.csv")
        for scenario in SCENARIOS
    }
    split_manifest = make_split_manifest(source_rows)
    with (output_dir / "beam_localization_split_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=("scenario", "seq_index", "within_domain_split", "zero_shot_transfer_split"),
        )
        writer.writeheader()
        writer.writerows(split_manifest)
    split_by_run = {(r["scenario"], r["seq_index"]): r for r in split_manifest}

    samples: list[dict] = []
    grouped: dict[tuple[int, str], list[tuple[dict, float]]] = defaultdict(list)
    split_sample_counts: Counter[str] = Counter()
    nan_power_counts: Counter[str] = Counter()
    label_audit: dict[str, Counter[str]] = defaultdict(Counter)

    for scenario in SCENARIOS:
        scenario_name = f"Scenario{scenario}"
        scenario_root = dataset_root / scenario_name
        bs_path = scenario_root / "unit1/GPS_data/gps_location.txt"
        bs_lat, bs_lon = map(float, bs_path.read_text(encoding="utf-8").split()[:2])

        for row in source_rows[scenario]:
            seq = str(row["seq_index"])
            split = split_by_run[(str(scenario), seq)]
            sample_id = f"{scenario}-{seq}-{row['index']}"
            power_rel = relative_path(row["unit1_pwr_60ghz"])
            gps_rel = relative_path(row["unit2_loc"])
            powers_raw = [float(v) for v in (scenario_root / power_rel).read_text(encoding="utf-8").split()]
            if len(powers_raw) != 64:
                raise ValueError(f"{sample_id}: expected 64 power entries, got {len(powers_raw)}")
            nan_indices = [i + 1 for i, value in enumerate(powers_raw) if not math.isfinite(value)]
            finite = [(value, i + 1) for i, value in enumerate(powers_raw) if math.isfinite(value)]
            finite_argmax = max(finite, key=lambda x: x[0])[1]
            beam_1 = int(row["unit1_beam"])
            if not 1 <= beam_1 <= 64:
                raise ValueError(f"{sample_id}: beam label outside 1..64: {beam_1}")
            if nan_indices:
                nan_power_counts[scenario_name] += 1
                label_audit[scenario_name]["nan_vectors"] += 1
                if beam_1 in nan_indices:
                    label_audit[scenario_name]["nan_at_supplied_label"] += 1
            else:
                label_audit[scenario_name]["finite_vectors"] += 1
                if finite_argmax == beam_1:
                    label_audit[scenario_name]["finite_vector_label_matches"] += 1

            gps = [float(v) for v in (scenario_root / gps_rel).read_text(encoding="utf-8").split()]
            if len(gps) != 2 or not all(math.isfinite(v) for v in gps):
                raise ValueError(f"{sample_id}: expected finite latitude and longitude")
            lat, lon = gps
            east, north = enu_from_lat_lon(lat, lon, bs_lat, bs_lon)
            sample = {
                "sample_id": sample_id,
                "scenario": scenario,
                "seq_index": seq,
                "source_index": int(row["index"]),
                "timestamp": row["time_stamp"],
                "unit2_interpolated_position": row["unit2_interpolated_position"] == "1",
                "split_within_domain": split["within_domain_split"],
                "split_zero_shot_transfer": split["zero_shot_transfer_split"],
                "obs_paths": {
                    "rgb": relative_path(row["unit1_rgb"]),
                    "lidar": relative_path(row["unit1_lidar"]),
                    "radar": relative_path(row["unit1_radar"]),
                    "power_vector": power_rel,
                    "base_station_gps": relative_path(row["unit1_loc"]),
                },
                "gps_target": {
                    "latitude_deg": lat,
                    "longitude_deg": lon,
                    "east_m": east,
                    "north_m": north,
                },
                "beam_target": {
                    "index_1based": beam_1,
                    "index_0based": beam_1 - 1,
                    "supplied_max_power": float(row["unit1_max_pwr"]),
                },
                "reward_data": {
                    "received_power_vector": [v if math.isfinite(v) else None for v in powers_raw],
                    "nan_indices_1based": nan_indices,
                    "vector_has_nan": bool(nan_indices),
                    "label_matches_finite_vector_argmax": not nan_indices and finite_argmax == beam_1,
                },
            }
            grouped[(scenario, seq)].append((sample, parse_timestamp(row["time_stamp"])))
            samples.append(sample)
            split_sample_counts[f"{scenario_name}/{split['within_domain_split']}"] += 1
            split_sample_counts[f"{scenario_name}/{split['zero_shot_transfer_split']}"] += 1

    # Order each episode by source index, preserving duplicate timestamps and flagging them.
    for episode in grouped.values():
        episode.sort(key=lambda pair: pair[0]["source_index"])
        for step, (sample, seconds) in enumerate(episode):
            dt = None
            if step:
                dt = seconds - episode[step - 1][1]
                if dt < 0:  # midnight rollover
                    dt += 86400
            sample["sequence_step"] = step
            sample["delta_from_previous_s"] = dt
            sample["duplicate_timestamp_from_previous"] = dt == 0
            sample["gap_over_0_2s_from_previous"] = dt is not None and dt > 0.2

    sequences: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for sample in samples:
        sequences[(sample["scenario"], sample["seq_index"])].append(sample)

    windows: list[dict] = []
    window_counts: Counter[str] = Counter()
    for episode in sequences.values():
        episode.sort(key=lambda sample: sample["sequence_step"])
        for anchor in range(HISTORY_LENGTH - 1, len(episode)):
            history = episode[anchor - HISTORY_LENGTH + 1 : anchor + 1]
            for horizon in HORIZONS:
                target_index = anchor + horizon
                if target_index >= len(episode):
                    continue
                target = episode[target_index]
                anchor_sample = history[-1]
                elapsed = parse_timestamp(target["timestamp"]) - parse_timestamp(anchor_sample["timestamp"])
                if elapsed < 0:
                    elapsed += 86400
                path_has_bad_step = any(
                    sample["duplicate_timestamp_from_previous"]
                    or sample["gap_over_0_2s_from_previous"]
                    for sample in episode[anchor + 1 : target_index + 1]
                )
                window_counts[f"h{horizon}/{target['scenario']}/{target['split_within_domain']}"] += 1
                windows.append(
                    {
                        "window_id": f"{anchor_sample['sample_id']}-h{horizon}",
                        "scenario": target["scenario"],
                        "seq_index": target["seq_index"],
                        "horizon_steps": horizon,
                        "history_length": HISTORY_LENGTH,
                        "history_sample_ids": [sample["sample_id"] for sample in history],
                        "anchor_sample_id": anchor_sample["sample_id"],
                        "target_sample_id": target["sample_id"],
                        "horizon_elapsed_s": elapsed,
                        "split_within_domain": target["split_within_domain"],
                        "split_zero_shot_transfer": target["split_zero_shot_transfer"],
                        "target_beam_index_0based": target["beam_target"]["index_0based"],
                        "target_position_east_m": target["gps_target"]["east_m"],
                        "target_position_north_m": target["gps_target"]["north_m"],
                        "target_position_interpolated": target["unit2_interpolated_position"],
                        "target_supplied_max_power": target["beam_target"]["supplied_max_power"],
                        "target_path_has_duplicate_or_long_step": path_has_bad_step,
                    }
                )

    write_jsonl(output_dir / "deepsense_aligned_samples.jsonl", samples)
    write_jsonl(output_dir / "deepsense_forecast_windows.jsonl", windows)
    metadata = {
        "dataset_root": str(dataset_root),
        "source_manifests": [f"scenario{n}_dev.csv" for n in SCENARIOS],
        "scenario_sample_counts": {
            f"Scenario{n}": sum(sample["scenario"] == n for sample in samples) for n in SCENARIOS
        },
        "sample_count": len(samples),
        "sequence_count": len(sequences),
        "history_length": HISTORY_LENGTH,
        "forecast_horizons_steps": list(HORIZONS),
        "windows_by_horizon": {
            str(h): sum(window["horizon_steps"] == h for window in windows) for h in HORIZONS
        },
        "split_sample_counts": dict(split_sample_counts),
        "nan_power_rows": dict(nan_power_counts),
        "beam_label_audit": {k: dict(v) for k, v in label_audit.items()},
        "window_counts_by_horizon_scenario_within_split": dict(window_counts),
        "coordinate_frame": "Local tangent ENU approximation in meters; origin is each scenario BS GPS, east is +x, north is +y.",
        "timestamp_policy": "Rows are ordered by source index within seq_index; actual time deltas are recorded. Duplicate and >0.2 s intervals are retained and flagged.",
        "role_policy": "history_sample_ids are input context. target_* fields are labels/reward only. Join target_sample_id to aligned samples for the complete target power vector.",
        "power_policy": "NaN powers are JSON null; supplied labels are preserved. For reward, use supplied_max_power only if the chosen labeled beam's vector entry is missing, and report sensitivity excluding such samples.",
        "split_manifest": "beam_localization_split_manifest.csv",
    }
    (output_dir / "deepsense_dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print(json.dumps({
        "samples": len(samples),
        "sequences": len(sequences),
        "windows": len(windows),
        "windows_by_horizon": metadata["windows_by_horizon"],
        "nan_power_rows": dict(nan_power_counts),
        "output_directory": str(output_dir),
    }, indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    main(root, output)
