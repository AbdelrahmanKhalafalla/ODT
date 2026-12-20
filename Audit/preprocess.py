"""STEP 2: Preprocessing pipeline (manifest-driven, for the COMBINED 31-34 layout).

Uses manifest.csv as the authoritative per-sample table:
  timestamp_s   -> real dt feature and burst/trajectory boundary detection
  beam_0idx     -> official ground-truth best beam (0-indexed)
  beam_relabeled-> NaN-relabel flag; these samples are DROPPED (cross-checked
                   against actual NaNs in the power matrix)
  unit2_lat/lon -> vehicle GPS (unit2 = mobile unit, unit1 = base station)
  unit2_spd_over_grnd_kmph -> vehicle speed feature

Also loads unit1_bs_location.json and computes vehicle-to-BS geometric
features (distance, bearing sin/cos) - the strongest prior for the
localization head.

Output (in CFG.out_dir), one file per stitched trajectory:
  power    (T, 64)  normalized power
  gps      (T, 2)   globally-normalized vehicle lat/lon
  best     (T,)     ground-truth best beam index (0-indexed)
  dt       (T,)     normalized log time-delta since previous step
  bs       (T, 3)   [normalized log BS distance, bearing sin, bearing cos]
  speed    (T,)     normalized vehicle speed
  mismatch info and drop counts are printed for the thesis dataset section
"""

import os
import json
import numpy as np

from config import CFG
import deepsense_io as io

EARTH_M = 111320.0  # meters per degree latitude (approx)


def bs_geometry(lat, lon, bs):
    """Distance (m) and bearing (rad) from vehicle to base station."""
    bs_lat, bs_lon = bs["latitude"], bs["longitude"]
    dlat = (lat - bs_lat) * EARTH_M
    dlon = (lon - bs_lon) * EARTH_M * np.cos(np.deg2rad(bs_lat))
    dist = np.sqrt(dlat ** 2 + dlon ** 2)
    bearing = np.arctan2(dlon, dlat)          # radians, -pi..pi
    return dist, bearing


def fit_gps_bounds(all_bounds):
    lat0 = min(b["lat0"] for b in all_bounds)
    lat1 = max(b["lat1"] for b in all_bounds)
    lon0 = min(b["lon0"] for b in all_bounds)
    lon1 = max(b["lon1"] for b in all_bounds)
    return {"lat0": lat0, "lat1": lat1, "lon0": lon0, "lon1": lon1}


def normalize_gps(lat, lon, bounds):
    nlat = (lat - bounds["lat0"]) / max(bounds["lat1"] - bounds["lat0"], 1e-12)
    nlon = (lon - bounds["lon0"]) / max(bounds["lon1"] - bounds["lon0"], 1e-12)
    return np.stack([nlat, nlon], axis=1)


def normalize_power(power, stats=None):
    if CFG.power_norm == "global_log":
        p = np.log2(1.0 + np.maximum(power, 0.0))
    elif CFG.power_norm == "global_minmax":
        p = power.copy()
    else:
        raise ValueError(CFG.power_norm)
    if stats is None:
        stats = {"min": float(p.min()), "max": float(p.max())}
    p = (p - stats["min"]) / max(stats["max"] - stats["min"], 1e-8)
    return p, stats


def stitch(ts, max_traj_len=100, gap_thresh=1.0):
    """Cut trajectories at timestamp gaps > gap_thresh s, then chunk long
    continuous runs into max_traj_len steps for transformer batching."""
    N = len(ts)
    jumps = np.zeros(N, dtype=bool)
    jumps[1:] = np.diff(ts) > gap_thresh
    starts = np.where(jumps)[0].tolist() + [N]
    trajs, prev = [], 0
    for end in starts:
        for a in range(prev, end, max_traj_len):
            b = min(a + max_traj_len, end)
            if b - a >= CFG.seq_len_per_burst:
                trajs.append(slice(a, b))
        prev = end
    return trajs


def process_scenario(scenario, pstats, gps_bounds, max_dt_norm=10.0):
    folder = io.scenario_dir(CFG.data_root, scenario)
    df = io.load_manifest(folder)
    power_raw = io.load_power(folder)
    bs = io.load_bs_location(folder)
    if df is None or power_raw is None or bs is None:
        raise RuntimeError(f"scenario{scenario}: missing manifest/power/bs_location")

    N = len(df)
    if power_raw.shape[1] != N:
        raise RuntimeError(f"scenario{scenario}: manifest has {N} rows, "
                           f"power has {power_raw.shape[1]} columns")

    ts = df["timestamp_s"].values.astype(np.float64)
    lat = df["unit2_lat"].values.astype(np.float64)
    lon = df["unit2_lon"].values.astype(np.float64)
    best_manifest = df["beam_0idx"].values.astype(np.int64)
    relabeled = df["beam_relabeled"].values.astype(bool)
    # speed has NaN gaps in the raw GPS log: interpolate, then edge-fill
    speed = (df["unit2_spd_over_grnd_kmph"].astype(np.float64)
             .interpolate(limit_direction="both").fillna(0.0).values)

    # --- drop policy: relabeled-flag OR any NaN in the power vector
    drop = relabeled | io.power_nan_mask(power_raw)
    n_flag = int(relabeled.sum())
    n_nan = int(io.power_nan_mask(power_raw).sum())
    print(f"  scenario{scenario}: dropping {int(drop.sum())} samples "
          f"(relabeled flag: {n_flag}, power NaN: {n_nan})")
    keep = ~drop
    ts, lat, lon, speed = ts[keep], lat[keep], lon[keep], speed[keep]
    best_manifest = best_manifest[keep]
    power_raw = power_raw[:, keep]

    # --- integrity check: manifest label vs power argmax
    bb = io.best_beam(power_raw)
    mism = (bb != best_manifest)
    print(f"  scenario{scenario}: label-vs-argmax mismatches: "
          f"{int(mism.sum())}/{len(bb)} ({100.0 * mism.mean():.2f}%)")
    best = best_manifest  # official label

    # --- normalization
    power, pstats = normalize_power(power_raw, pstats)
    gps = normalize_gps(lat, lon, gps_bounds)
    dist, bearing = bs_geometry(lat, lon, bs)
    bs_feat = np.stack([
        np.log1p(dist) / np.log1p(dist.max()),   # normalized log distance
        np.sin(bearing), np.cos(bearing),
    ], axis=1).astype(np.float32)
    dt = np.zeros(len(ts), dtype=np.float32)
    dt[1:] = np.clip(np.log1p(np.maximum(np.diff(ts), 0.0)) /
                     np.log1p(max_dt_norm), 0.0, 1.0)
    spd_n = (speed / max(speed.max(), 1e-6)).astype(np.float32)

    # --- stitch and save
    trajs = stitch(ts)
    os.makedirs(CFG.out_dir, exist_ok=True)
    saved = []
    for i, sl in enumerate(trajs):
        T = sl.stop - sl.start
        out = os.path.join(CFG.out_dir, f"traj_s{scenario}_{i:04d}.npz")
        np.savez_compressed(
            out,
            power=power[:, sl].T.astype(np.float32),   # (T, 64)
            gps=gps[sl].astype(np.float32),            # (T, 2)
            best=best[sl],                             # (T,)
            dt=dt[sl],                                 # (T,)
            bs=bs_feat[sl],                            # (T, 3)
            speed=spd_n[sl],                           # (T,)
            scenario=scenario,
        )
        saved.append(out)
    print(f"  scenario{scenario}: {len(ts)} kept samples -> {len(saved)} trajectories")
    return pstats, saved


def main():
    np.random.seed(CFG.seed)
    # pass 1: GPS bounds (global constants; all scenarios are the same city)
    bounds_list = []
    for s in CFG.scenarios:
        folder = io.scenario_dir(CFG.data_root, s)
        df = io.load_manifest(folder)
        lat, lon = df["unit2_lat"].values, df["unit2_lon"].values
        bounds_list.append({"lat0": lat.min(), "lat1": lat.max(),
                            "lon0": lon.min(), "lon1": lon.max()})
    gps_bounds = fit_gps_bounds(bounds_list)

    all_saved = {"train": [], "val": [], "test": []}
    pstats = None
    for s in CFG.scenarios:
        pstats, saved = process_scenario(s, pstats, gps_bounds)
        if s in CFG.train_scenarios:
            rng = np.random.RandomState(CFG.seed)
            idx = rng.permutation(len(saved))
            if len(saved) < 3:
                print(f"  [warn] scenario{s}: {len(saved)} trajectories; val reuses train")
                all_saved["train"].extend(saved)
                all_saved["val"].extend(saved)
            else:
                n_val = max(1, int(CFG.val_fraction * len(saved)))
                all_saved["val"].extend(saved[i] for i in idx[:n_val])
                all_saved["train"].extend(saved[i] for i in idx[n_val:])
        else:
            all_saved["test"].extend(saved)

    with open(os.path.join(CFG.out_dir, "splits.json"), "w") as f:
        json.dump(all_saved, f, indent=1)
    with open(os.path.join(CFG.out_dir, "norm_stats.json"), "w") as f:
        json.dump({"power": pstats, "gps": gps_bounds}, f, indent=1)
    for k, v in all_saved.items():
        print(f"{k}: {len(v)} trajectories")


if __name__ == "__main__":
    main()
