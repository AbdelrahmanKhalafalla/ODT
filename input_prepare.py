#!/usr/bin/env python3
"""
build_cache.py -- Task 1: one-time feature cache for DeepSense Sc31-34.

Reads deepsense_aligned_samples.jsonl, groups samples into episodes,
encodes every frame with FROZEN, deterministic encoders, and writes one
.npz per episode + index.json.

Rule: nothing here depends on the train/test splits. No PCA, no scalers,
no dataset normalisation -- those are fitted per fold later.

Fill in every TODO. Run one scenario at a time:
    python build_cache.py --scenario 32
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

N_BEAMS = 64
MIN_EPISODE_LEN = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# 1. Episodes
# --------------------------------------------------------------------------
def load_samples(jsonl_path):
    with open(jsonl_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def time_key(sample):
    # TODO: return the field that gives the true temporal order
    #       (timestamp or absolute index). Print one sample to find it.
    raise NotImplementedError


def is_break(prev, cur):
    # TODO: return True if there is a duplicate or a long time gap between
    #       prev and cur (reuse your path_has_duplicate_or_long_step logic).
    raise NotImplementedError


def build_episodes(samples, scenario):
    runs = defaultdict(list)
    for s in samples:
        if s["scenario"] == scenario:
            runs[s["seq_index"]].append(s)

    episodes = []
    for seq_index, run in sorted(runs.items()):
        run.sort(key=time_key)
        current = [run[0]]
        for prev, cur in zip(run[:-1], run[1:]):
            if is_break(prev, cur):
                episodes.append((seq_index, current))
                current = []
            current.append(cur)
        episodes.append((seq_index, current))

    return [(seq, ep) for seq, ep in episodes if len(ep) >= MIN_EPISODE_LEN]


# --------------------------------------------------------------------------
# 2. Encoders (frozen, deterministic)
# --------------------------------------------------------------------------
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def make_camera_encoder():
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m.fc = torch.nn.Identity()          # -> 512-d
    return m.eval().to(DEVICE)


def load_rgb(path):
    """Letterbox to 3x160x256 in [0,1], then ImageNet-normalise."""
    with Image.open(path) as src:
        img = src.convert("RGB").resize((256, 144), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (256, 160))
    canvas.paste(img, (0, 8))
    x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


@torch.no_grad()
def encode_camera(model, paths, batch_size=64):
    out = []
    for i in range(0, len(paths), batch_size):
        batch = torch.stack([load_rgb(p) for p in paths[i:i + batch_size]]).to(DEVICE)
        out.append(model(batch).cpu().numpy())
    return np.concatenate(out).astype(np.float32)            # (T, 512)


def read_ascii_ply(path):
    """ASCII .ply -> (N, 4) float32 array: x, y, z, intensity (scaled to [0, 1])."""
    with open(path, "r", encoding="ascii") as f:
        n_vertices, properties, in_vertex = None, [], False
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "format" and parts[1] != "ascii":
                raise ValueError(f"Expected ASCII PLY: {path}")
            if parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_vertices = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                properties.append(parts[-1])
            elif parts[0] == "end_header":
                break
        if n_vertices is None:
            raise ValueError(f"Missing vertex count in PLY: {path}")
        points = np.loadtxt(f, dtype=np.float32, max_rows=n_vertices)

    if points.ndim == 1:
        points = points[None, :]
    names = ("x", "y", "z", "intensity")
    if not all(n in properties for n in names):
        raise ValueError(f"Unexpected PLY properties {properties}: {path}")
    points = points[:, [properties.index(n) for n in names]]
    points[:, 3] /= 65535.0
    return points


# Radar cube axes -- CHECK these against the DeepSense radar docs before running.
ANT_AXIS, SAMPLE_AXIS, CHIRP_AXIS = 0, 1, 2                   # (4, 256, 250)


def encode_radar(cube):
    """Complex cube -> (range-angle 32x16, range-Doppler 32x16), log magnitude."""
    r = np.fft.fft(cube, axis=SAMPLE_AXIS)                    # range FFT

    # TODO (range-Doppler): FFT along CHIRP_AXIS, fftshift that axis,
    #       take |.|, sum over ANT_AXIS -> shape (range, doppler)
    rd = None

    # TODO (range-angle): FFT along ANT_AXIS with n=64 (zero-padding),
    #       fftshift that axis, take |.|, sum over CHIRP_AXIS
    #       -> arrange as (range, angle)
    ra = None

    def pool(m):
        t = torch.from_numpy(np.log1p(m).astype(np.float32))[None, None]
        return F.adaptive_avg_pool2d(t, (32, 16))[0, 0].numpy()

    return pool(ra), pool(rd)


# BEV area -- TODO: set from the data. Print the 1st/99th percentiles of
# x and y over ~50 point clouds and choose bounds that cover the road.
X_RANGE = (None, None)
Y_RANGE = (None, None)
GRID = 32


def encode_lidar(points):
    """Full point cloud (N, 4: x,y,z,intensity) -> (2, 32, 32): count, max height."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    keep = (x >= X_RANGE[0]) & (x < X_RANGE[1]) & (y >= Y_RANGE[0]) & (y < Y_RANGE[1])
    x, y, z = x[keep], y[keep], z[keep]

    ix = ((x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * GRID).astype(int)
    iy = ((y - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) * GRID).astype(int)

    count = np.zeros((GRID, GRID), np.float32)
    height = np.full((GRID, GRID), -np.inf, np.float32)
    # TODO: fill count (np.add.at) and height (np.maximum.at) using ix, iy, z
    # TODO: replace -inf in empty cells with 0; use log1p(count)
    return np.stack([count, height])


# --------------------------------------------------------------------------
# 3. Targets / metadata
# --------------------------------------------------------------------------
def extract_targets(sample):
    vec = sample["reward_data"]["received_power_vector"]
    power = np.array([np.nan if v is None else v for v in vec], np.float32)
    valid = np.array([v is not None for v in vec], bool)
    # TODO: fill these from the sample's fields
    beam = None            # int, 0-based beam label
    position = None        # (east_m, north_m)
    pos_interp = None      # bool
    gps_raw = None         # raw GPS (lat, lon) -- kept separate, NOT an input
    return power, valid, beam, position, pos_interp, gps_raw


# --------------------------------------------------------------------------
# 4. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)   # aligned_samples.jsonl
    ap.add_argument("--out", type=Path, default=Path("cache"))
    args = ap.parse_args()

    out_dir = args.out / f"sc{args.scenario}"
    out_dir.mkdir(parents=True, exist_ok=True)
    root = args.dataset_root / f"Scenario{args.scenario}"
    cam_model = make_camera_encoder()

    episodes = build_episodes(load_samples(args.samples), args.scenario)
    index = []
    for k, (seq_index, ep) in enumerate(episodes):
        path = out_dir / f"ep_{seq_index:03d}_{k:03d}.npz"
        if not path.exists():                                 # resume after a crash
            cam = encode_camera(cam_model, [root / s["obs_paths"]["rgb"] for s in ep])
            ra, rd = zip(*(encode_radar(np.load(root / s["obs_paths"]["radar"])) for s in ep))
            lidar = [encode_lidar(read_ascii_ply(root / s["obs_paths"]["lidar"])) for s in ep]
            tg = list(zip(*(extract_targets(s) for s in ep)))

            np.savez_compressed(
                path,
                cam=cam, radar_ra=np.stack(ra), radar_rd=np.stack(rd), lidar=np.stack(lidar),
                power=np.stack(tg[0]), power_valid=np.stack(tg[1]),
                beam=np.array(tg[2]), position=np.array(tg[3], np.float32),
                pos_interp=np.array(tg[4]), gps_raw=np.array(tg[5], np.float64),
                sample_ids=np.array([s["sample_id"] for s in ep]),
                time=np.array([time_key(s) for s in ep]),
                scenario=args.scenario, seq_index=seq_index, episode_k=k,
            )
        index.append({"scenario": args.scenario, "seq_index": seq_index,
                      "episode_k": k, "T": len(ep), "path": str(path)})
        print(f"[{k + 1}/{len(episodes)}] {path.name}  T={len(ep)}")

    with open(out_dir / "index.json", "w") as f:
        json.dump(index, f, indent=1)

    # TODO: run the checks (separate script is fine, check_cache.py):
    #   1. no NaN/Inf in features; all arrays share T
    #   2. power value range -> linear or dB?
    #   3. % of fully valid steps where beam == argmax(power)
    #   4. % invalid power entries
    #   5. determinism: encode one sample twice -> identical
    #   6. plot one range-angle map + one BEV grid next to its camera frame


if __name__ == "__main__":
    main()