"""Generates a synthetic DeepSense-like combined dataset (scenarios 31-34)
so the whole pipeline can be smoke-tested WITHOUT the real data.

Creates per scenario:
  scenario<id>/unit1_BeamSpaceMISO_rx_pwr_64.mat  (64 x N power, v5 mat)
  scenario<id>/unit1_gps_.json                    (lat/lon/timestamp per sample)
  scenario<id>/unit1_radar<i>.mat, unit1_lidar_<i>.mat (dummy, small)

Power model: a slowly rotating "best beam" following a moving vehicle,
with realistic-ish power falloff around the true beam.
"""

import json
import os
import numpy as np
from scipy.io import savemat

N_PER = {"31": 400, "32": 500, "33": 450, "34": 550}  # small for smoke test
NUM_BEAMS = 64

rng = np.random.RandomState(0)


def make_scenario(root, sid):
    folder = os.path.join(root, f"scenario{sid}")
    os.makedirs(folder, exist_ok=True)
    N = N_PER[sid]
    # vehicle moves smoothly; best beam drifts with heading
    heading = np.cumsum(rng.randn(N) * 0.05)
    best = np.clip((np.sin(heading) * 20 + 32).astype(int), 0, NUM_BEAMS - 1)
    power = np.zeros((NUM_BEAMS, N))
    for i, b in enumerate(best):
        dist = (np.arange(NUM_BEAMS) - b) % NUM_BEAMS
        dist = np.minimum(dist, NUM_BEAMS - dist)  # circular distance
        power[:, i] = np.exp(-0.5 * (dist / 3.0) ** 2) * rng.uniform(0.8, 1.0)
    power *= rng.uniform(50, 100)  # arbitrary dB-ish scale
    savemat(os.path.join(folder, "unit1_BeamSpaceMISO_rx_pwr_64.mat"),
            {"preprocessed_rx_pwr": power})

    lat = 33.7 + 1e-4 * np.cumsum(rng.randn(N) * 0.3 + 0.2)   # smooth drive
    lon = 73.0 + 1e-4 * np.cumsum(rng.randn(N) * 0.3)
    ts = (np.arange(N) * 0.1).tolist()  # 10 Hz
    with open(os.path.join(folder, "unit1_gps_.json"), "w") as f:
        json.dump([{"latitude": float(la), "longitude": float(lo),
                    "timestamp": float(t)} for la, lo, t in zip(lat, lon, ts)], f)

    for i in range(3):  # a few dummy radar/lidar files
        savemat(os.path.join(folder, f"unit1_radar{i}.mat"),
                {"range_azimuth": rng.randn(256, 256).astype(np.float32)})
        savemat(os.path.join(folder, f"unit1_lidar_{i}.mat"),
                {"points": rng.randn(1000, 3).astype(np.float32)})
    print(f"scenario{sid}: wrote {N} samples")


if __name__ == "__main__":
    root = "./mock_deepsense"
    for sid in ("31", "32", "33", "34"):
        make_scenario(root, sid)
    print("mock dataset ready at", root)