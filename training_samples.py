#!/usr/bin/env python3
"""Fit modality/position statistics on unique training samples only."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_ROOT = Path(r"C:/Users/Abdelrahman/Desktop")
DEFAULT_OUTPUT = Path(r"C:/Users/Abdelrahman/Documents/Codex/2026-12-12/su/outputs")
POINT_COUNT = 2048


def read_ascii_ply(path: Path) -> np.ndarray:
    with path.open("r", encoding="ascii") as f:
        n_vertices = None
        properties = []
        in_vertex_element = False
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "format" and parts[1] != "ascii":
                raise ValueError(f"Expected ASCII PLY: {path}")
            if parts[0] == "element":
                in_vertex_element = parts[1] == "vertex"
                if in_vertex_element:
                    n_vertices = int(parts[2])
            elif parts[0] == "property" and in_vertex_element:
                properties.append(parts[-1])
            elif parts[0] == "end_header":
                break
        if n_vertices is None:
            raise ValueError(f"Missing vertex count: {path}")
        points = np.loadtxt(f, dtype=np.float32, max_rows=n_vertices)

    if points.ndim == 1:
        points = points[None, :]
    names = ("x", "y", "z", "intensity")
    if not all(name in properties for name in names):
        raise ValueError(f"Unexpected PLY properties {properties}: {path}")
    points = points[:, [properties.index(name) for name in names]]
    points[:, 3] /= 65535.0
    return points


def sample_points(points: np.ndarray, sample_id: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(sample_id.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    replace = len(points) < POINT_COUNT
    return points[rng.choice(len(points), size=POINT_COUNT, replace=replace)]


def update_stats(total, total_sq, count, array, reduce_axes):
    values = np.asarray(array, dtype=np.float64)
    finite = np.isfinite(values)
    safe = np.where(finite, values, 0.0)
    total += safe.sum(axis=reduce_axes)
    total_sq += np.square(safe).sum(axis=reduce_axes)
    count += finite.sum(axis=reduce_axes)
    return total, total_sq, count


def finalize_stats(total, total_sq, count):
    mean = total / np.maximum(count, 1)
    variance = total_sq / np.maximum(count, 1) - np.square(mean)
    std = np.sqrt(np.maximum(variance, 1e-12))
    return mean, std


def main(dataset_root: Path, output_dir: Path) -> None:
    samples_path = output_dir / "deepsense_aligned_samples.jsonl"
    samples = [json.loads(line) for line in samples_path.open(encoding="utf-8")]
    train = [s for s in samples if s["split_within_domain"] == "train"]
    if not train:
        raise ValueError("No training samples found. Check the split manifest and aligned data.")

    scenarios = Counter(f"Scenario{s['scenario']}" for s in train)
    rgb_sum, rgb_sq, rgb_n = np.zeros(3), np.zeros(3), np.zeros(3, dtype=np.int64)
    radar_sum, radar_sq, radar_n = np.zeros(8), np.zeros(8), np.zeros(8, dtype=np.int64)
    lidar_sum, lidar_sq, lidar_n = np.zeros(4), np.zeros(4), np.zeros(4, dtype=np.int64)
    position_sum, position_sq = np.zeros(2), np.zeros(2)
    nonfinite_radar_values = 0

    for i, sample in enumerate(train, start=1):
        scenario_root = dataset_root / f"Scenario{sample['scenario']}"
        paths = sample["obs_paths"]

        image_path = scenario_root / paths["rgb"]
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize((256, 144), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (256, 160), (0, 0, 0))
        canvas.paste(image, (0, 8))
        rgb = np.asarray(canvas, dtype=np.float32) / 255.0
        rgb = np.transpose(rgb, (2, 0, 1))
        rgb_sum, rgb_sq, rgb_n = update_stats(rgb_sum, rgb_sq, rgb_n, rgb, (1, 2))

        radar_path = scenario_root / paths["radar"]
        radar_complex = np.load(radar_path)
        if radar_complex.shape != (4, 256, 250):
            raise ValueError(f"Unexpected radar shape {radar_complex.shape}: {radar_path}")
        radar = np.concatenate([radar_complex.real, radar_complex.imag], axis=0).astype(np.float32)
        nonfinite_radar_values += int((~np.isfinite(radar)).sum())
        radar_sum, radar_sq, radar_n = update_stats(radar_sum, radar_sq, radar_n, radar, (1, 2))

        lidar_path = scenario_root / paths["lidar"]
        lidar = sample_points(read_ascii_ply(lidar_path), sample["sample_id"])
        lidar_sum, lidar_sq, lidar_n = update_stats(lidar_sum, lidar_sq, lidar_n, lidar, (0,))

        position = np.array(
            [sample["gps_target"]["east_m"], sample["gps_target"]["north_m"]],
            dtype=np.float64,
        )
        position_sum += position
        position_sq += np.square(position)

        if i % 1000 == 0:
            print(f"Processed {i}/{len(train)} unique training samples", flush=True)

    rgb_mean, rgb_std = finalize_stats(rgb_sum, rgb_sq, rgb_n)
    radar_mean, radar_std = finalize_stats(radar_sum, radar_sq, radar_n)
    lidar_mean, lidar_std = finalize_stats(lidar_sum, lidar_sq, lidar_n)
    position_mean = position_sum / len(train)
    position_variance = position_sq / len(train) - np.square(position_mean)
    position_std = np.sqrt(np.maximum(position_variance, 1e-12))

    result = {
        "fitted_on": "unique source samples from split_within_domain=train only (Scenarios 32-34)",
        "training_sample_count": len(train),
        "training_samples_by_scenario": dict(scenarios),
        "input_shapes": {
            "rgb_chw": [3, 160, 256],
            "radar_real_imag_chw": [8, 256, 250],
            "lidar_points_features": [POINT_COUNT, 4],
        },
        "rgb_0_1": {"mean": rgb_mean.tolist(), "std": rgb_std.tolist()},
        "radar_real_imag_per_channel": {
            "channel_order": ["real_rx0", "real_rx1", "real_rx2", "real_rx3", "imag_rx0", "imag_rx1", "imag_rx2", "imag_rx3"],
            "mean": radar_mean.tolist(),
            "std": radar_std.tolist(),
            "nonfinite_values_seen": nonfinite_radar_values,
        },
        "lidar_xyz_intensity_0_1": {
            "feature_order": ["x", "y", "z", "intensity"],
            "mean": lidar_mean.tolist(),
            "std": lidar_std.tolist(),
            "intensity_divisor": 65535.0,
            "point_sampling": f"deterministic SHA-256 seeded sample of {POINT_COUNT} points per source frame",
        },
        "position_enu_m": {
            "feature_order": ["east_m", "north_m"],
            "mean": position_mean.tolist(),
            "std": position_std.tolist(),
        },
        "normalization": "For each feature, normalized_value=(value-mean)/std. Apply these saved training statistics unchanged to validation/test.",
        "excluded_from_stats": ["Scenario 31", "validation runs", "test runs", "future reward vectors"],
    }
    out_path = output_dir / "deepsense_normalization_stats.json"
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "training_samples": len(train),
        "training_by_scenario": dict(scenarios),
        "radar_nonfinite_values": nonfinite_radar_values,
        "saved": str(out_path),
    }, indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    main(root, output)
