#!/usr/bin/env python3
"""Lazy PyTorch loader for prepared DeepSense6G Scenarios 31-34.

This loader reads only the five history frames as model inputs. The future
beam, position, and power vector are returned separately as targets/reward.
It does not load the 64-beam power sweep into the model input.

Example:
  python deepsense_loader.py --horizon 1 --batch-size 1
  python deepsense_loader.py --split-column split_zero_shot_transfer \
      --test-zero-shot --horizon 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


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
            raise ValueError(f"Missing vertex count in PLY: {path}")
        points = np.loadtxt(f, dtype=np.float32, max_rows=n_vertices)

    if points.ndim == 1:
        points = points[None, :]
    feature_names = ("x", "y", "z", "intensity")
    if not all(name in properties for name in feature_names):
        raise ValueError(f"Unexpected PLY properties {properties}: {path}")
    points = points[:, [properties.index(name) for name in feature_names]]
    points[:, 3] /= 65535.0
    return points


def deterministic_point_sample(points: np.ndarray, sample_id: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(sample_id.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), size=POINT_COUNT, replace=len(points) < POINT_COUNT)]


def preprocess_frame(sample: dict, dataset_root: Path) -> dict[str, np.ndarray]:
    """Decode one source sample into fixed-size RGB, radar, and LiDAR arrays."""
    scenario_root = dataset_root / f"Scenario{sample['scenario']}"
    paths = sample["obs_paths"]

    # Source images are 960x540 (16:9). Resize without distorting, then pad.
    with Image.open(scenario_root / paths["rgb"]) as source:
        image = source.convert("RGB").resize((256, 144), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (256, 160), (0, 0, 0))
    canvas.paste(image, (0, 8))
    rgb = np.asarray(canvas, dtype=np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))  # (3, 160, 256)

    radar_complex = np.load(scenario_root / paths["radar"])
    if radar_complex.shape != (4, 256, 250):
        raise ValueError(f"Unexpected radar shape {radar_complex.shape}: {sample['sample_id']}")
    radar = np.concatenate([radar_complex.real, radar_complex.imag], axis=0).astype(np.float32)
    if not np.isfinite(radar).all():
        raise ValueError(f"Non-finite radar value: {sample['sample_id']}")

    lidar_points = read_ascii_ply(scenario_root / paths["lidar"])
    lidar = deterministic_point_sample(lidar_points, sample["sample_id"]).astype(np.float32)

    return {"rgb": rgb, "radar": radar, "lidar": lidar}


class DeepSenseWindowDataset(Dataset):
    def __init__(
        self,
        dataset_root: Path,
        output_dir: Path,
        horizon: int,
        split: str,
        split_column: str = "split_within_domain",
    ):
        if horizon not in (1, 5):
            raise ValueError("Prepared horizons are 1 and 5 steps.")
        self.dataset_root = Path(dataset_root)
        self.output_dir = Path(output_dir)
        self.horizon = horizon
        self.split = split
        self.split_column = split_column

        stats_path = self.output_dir / "deepsense_normalization_stats.json"
        with stats_path.open(encoding="utf-8") as f:
            self.stats = json.load(f)

        with (self.output_dir / "deepsense_aligned_samples.jsonl").open(encoding="utf-8") as f:
            self.samples = {row["sample_id"]: row for row in map(json.loads, f)}

        with (self.output_dir / "deepsense_forecast_windows.jsonl").open(encoding="utf-8") as f:
            all_windows = [json.loads(line) for line in f]

        if split_column not in ("split_within_domain", "split_zero_shot_transfer"):
            raise ValueError(f"Unsupported split column: {split_column}")
        self.windows = [
            w for w in all_windows
            if w["horizon_steps"] == horizon and w[split_column] == split
        ]
        if not self.windows:
            raise ValueError(f"No windows for {split_column}={split}, horizon={horizon}")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        window = self.windows[index]
        history = [self.samples[sid] for sid in window["history_sample_ids"]]
        target = self.samples[window["target_sample_id"]]

        # Guard against cross-run or cross-split windows.
        run_keys = {(s["scenario"], s["seq_index"]) for s in history}
        if len(run_keys) != 1 or next(iter(run_keys)) != (window["scenario"], window["seq_index"]):
            raise ValueError(f"History crosses an episode boundary: {window['window_id']}")
        for sample in history + [target]:
            if sample[self.split_column] != window[self.split_column]:
                raise ValueError(f"History/target split mismatch: {window['window_id']}")

        frames = [preprocess_frame(sample, self.dataset_root) for sample in history]
        inputs = {
            name: torch.from_numpy(np.stack([frame[name] for frame in frames]))
            for name in ("rgb", "radar", "lidar")
        }

        # Apply training-only statistics, unchanged on validation/test.
        rgb_mean = torch.tensor(self.stats["rgb_0_1"]["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        rgb_std = torch.tensor(self.stats["rgb_0_1"]["std"], dtype=torch.float32).view(1, 3, 1, 1)
        radar_mean = torch.tensor(self.stats["radar_real_imag_per_channel"]["mean"], dtype=torch.float32).view(1, 8, 1, 1)
        radar_std = torch.tensor(self.stats["radar_real_imag_per_channel"]["std"], dtype=torch.float32).view(1, 8, 1, 1)
        lidar_mean = torch.tensor(self.stats["lidar_xyz_intensity_0_1"]["mean"], dtype=torch.float32).view(1, 1, 4)
        lidar_std = torch.tensor(self.stats["lidar_xyz_intensity_0_1"]["std"], dtype=torch.float32).view(1, 1, 4)

        inputs["rgb"] = (inputs["rgb"] - rgb_mean) / rgb_std
        inputs["radar"] = (inputs["radar"] - radar_mean) / radar_std
        inputs["lidar"] = (inputs["lidar"] - lidar_mean) / lidar_std

        position_mean = torch.tensor(self.stats["position_enu_m"]["mean"], dtype=torch.float32)
        position_std = torch.tensor(self.stats["position_enu_m"]["std"], dtype=torch.float32)
        position_m = torch.tensor(
            [window["target_position_east_m"], window["target_position_north_m"]],
            dtype=torch.float32,
        )
        power_values = target["reward_data"]["received_power_vector"]
        power_valid = [value is not None for value in power_values]
        reward_power = [float("nan") if value is None else value for value in power_values]

        targets = {
            "beam": torch.tensor(window["target_beam_index_0based"], dtype=torch.long),
            "position": (position_m - position_mean) / position_std,
            "position_meters": position_m,
            "position_interpolated": torch.tensor(window["target_position_interpolated"], dtype=torch.bool),
            "reward_power": torch.tensor(reward_power, dtype=torch.float32),
            "power_valid": torch.tensor(power_valid, dtype=torch.bool),
            "supplied_max_power": torch.tensor(target["beam_target"]["supplied_max_power"], dtype=torch.float32),
        }
        metadata = {
            "window_id": window["window_id"],
            "scenario": window["scenario"],
            "seq_index": window["seq_index"],
            "horizon_steps": window["horizon_steps"],
            "horizon_elapsed_s": window["horizon_elapsed_s"],
            "path_has_duplicate_or_long_step": window["target_path_has_duplicate_or_long_step"],
        }
        return inputs, targets, metadata


def verify_run_splits(windows: list[dict]) -> None:
    assignments = defaultdict(set)
    for window in windows:
        assignments[(window["scenario"], window["seq_index"])].add(window["split_within_domain"])
    mixed = {run: splits for run, splits in assignments.items() if len(splits) != 1}
    if mixed:
        raise ValueError(f"Runs assigned to multiple within-domain splits: {list(mixed)[:5]}")
    if any(w["scenario"] == 31 and w["split_within_domain"] != "cross_domain_only" for w in windows):
        raise ValueError("Scenario 31 must remain excluded from within-domain training/validation/test.")


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--horizon", type=int, choices=(1, 5), default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--test-zero-shot", action="store_true")
    args = parser.parse_args()

    windows_path = args.output_dir / "deepsense_forecast_windows.jsonl"
    with windows_path.open(encoding="utf-8") as f:
        windows = [json.loads(line) for line in f]
    verify_run_splits(windows)

    train = DeepSenseWindowDataset(args.dataset_root, args.output_dir, args.horizon, "train")
    validation = DeepSenseWindowDataset(args.dataset_root, args.output_dir, args.horizon, "validation")
    test = DeepSenseWindowDataset(args.dataset_root, args.output_dir, args.horizon, "test")
    transfer_test = DeepSenseWindowDataset(
        args.dataset_root,
        args.output_dir,
        args.horizon,
        "test_zero_shot",
        split_column="split_zero_shot_transfer",
    )

    print(f"horizon={args.horizon}; examples train/validation/test/zero-shot: "
          f"{len(train)}/{len(validation)}/{len(test)}/{len(transfer_test)}")
    print("within-domain train scenarios:", dict(Counter(w["scenario"] for w in train.windows)))
    print("zero-shot test scenarios:", dict(Counter(w["scenario"] for w in transfer_test.windows)))

    selected = transfer_test if args.test_zero_shot else train
    loader = make_loader(selected, args.batch_size, shuffle=not args.test_zero_shot, num_workers=args.num_workers)
    inputs, targets, metadata = next(iter(loader))
    print("input batch shapes:", {name: tuple(value.shape) for name, value in inputs.items()})
    print("target batch shapes:", {name: tuple(value.shape) for name, value in targets.items()})
    print("first batch scenario:", metadata["scenario"])


if __name__ == "__main__":
    main()
