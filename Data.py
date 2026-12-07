"""
Data layer for the DeepSense 6G beam-tracking environment (Sc31-34).

Loads each scenario once, groups samples into drives, repairs NaN beam
powers, converts GPS to metres relative to the base station, and splits
drives into train/test. Results are cached to an .npz so later runs load
in seconds.

Usage:
    from data import load_scenarios, split_drives
    drives = load_scenarios([31, 32, 33, 34])
    train, test = split_drives(drives, test_frac=0.2, seed=0)

Run directly to check the data:
    python data.py 31 32 33 34
"""

import os
import pickle
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ config
POWER_COL = "unit1_pwr_60ghz"  # path to .txt with 64 beam powers
SEQ_COL = "seq_index"          # drive / sequence id
TIME_COL = "index"             # ordering inside a drive
BS_LOC_COL = "unit1_loc"       # path to .txt with BS lat, lon
UE_LOC_COL = "unit2_loc"       # path to .txt with vehicle lat, lon

LIGHTING = {31: "day", 32: "day", 33: "night", 34: "night"}
EARTH_R = 6_371_000.0

# scenarioXX folders live next to the ODT folder (Thesis/scenario31 ...)
DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


# ------------------------------------------------------------------ helpers
def _read_txt(scenario_dir, rel_path):
    rel_path = rel_path[2:] if rel_path.startswith("./") else rel_path
    return np.loadtxt(os.path.join(scenario_dir, rel_path))


def repair_powers(powers):
    """Fill NaN beam powers by interpolation across beam index; samples with
    no valid beam are filled from neighbouring time steps.
    Returns (repaired_powers, n_bad_samples)."""
    powers = powers.astype(float).copy()
    bad = np.isnan(powers)
    n_bad = int(bad.any(axis=1).sum())
    if n_bad == 0:
        return powers, 0
    beams = np.arange(powers.shape[1])
    for t in np.where(bad.any(axis=1) & ~bad.all(axis=1))[0]:
        ok = ~bad[t]
        powers[t, ~ok] = np.interp(beams[~ok], beams[ok], powers[t, ok])
    full = np.isnan(powers).all(axis=1)
    if full.any():
        if full.all():
            raise ValueError("Drive has no valid power samples.")
        ts = np.arange(len(powers))
        for b in beams:
            powers[full, b] = np.interp(ts[full], ts[~full], powers[~full, b])
    return powers, n_bad


def latlon_to_xy(latlon, ref_latlon):
    """Equirectangular projection -> metres (x east, y north) relative to ref."""
    lat, lon = np.radians(latlon[:, 0]), np.radians(latlon[:, 1])
    lat0, lon0 = np.radians(ref_latlon[0]), np.radians(ref_latlon[1])
    x = (lon - lon0) * np.cos(lat0) * EARTH_R
    y = (lat - lat0) * EARTH_R
    return np.stack([x, y], axis=1)


# ------------------------------------------------------------------ loading
def _load_scenario_raw(scenario_dir, scenario_id):
    """Read one scenario from its CSV and .txt files (slow: file I/O)."""
    csv_name = next(f for f in os.listdir(scenario_dir) if f.endswith(".csv"))
    df = pd.read_csv(os.path.join(scenario_dir, csv_name))

    missing = [c for c in (POWER_COL, SEQ_COL, TIME_COL, BS_LOC_COL, UE_LOC_COL)
               if c not in df.columns]
    if missing:
        raise KeyError(f"[scenario {scenario_id}] missing columns {missing}. "
                       f"Available: {list(df.columns)}")

    bs_ref = _read_txt(scenario_dir, df[BS_LOC_COL].iloc[0])
    drives, n_repaired = [], 0
    for seq_id, g in df.groupby(SEQ_COL):
        g = g.sort_values(TIME_COL)
        powers = np.stack([_read_txt(scenario_dir, p) for p in g[POWER_COL]])
        powers, n_bad = repair_powers(powers)
        n_repaired += n_bad
        latlon = np.stack([_read_txt(scenario_dir, p) for p in g[UE_LOC_COL]])
        drives.append({
            "scenario": scenario_id,
            "lighting": LIGHTING.get(scenario_id, "unknown"),
            "seq_id": int(seq_id),
            "uid": (scenario_id, int(seq_id)),
            "rows": g.index.to_numpy(),
            "powers": powers.astype(np.float32),   # (T, 64)
            "pos": latlon_to_xy(latlon, bs_ref).astype(np.float32),  # (T, 2) metres
        })
    print(f"[scenario {scenario_id}] {len(drives)} drives, {len(df)} samples, "
          f"repaired NaN powers in {n_repaired} samples")
    return drives


def load_scenario(scenario_id, root=DEFAULT_ROOT, cache_dir=DEFAULT_CACHE,
                  refresh=False):
    """Load one scenario, from cache if available."""
    cache_path = os.path.join(cache_dir, f"scenario{scenario_id}.pkl")
    if not refresh and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    sdir = os.path.join(root, f"scenario{scenario_id}")
    if not os.path.isdir(sdir):
        raise FileNotFoundError(f"Scenario folder not found: {os.path.abspath(sdir)}")
    drives = _load_scenario_raw(sdir, scenario_id)
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(drives, f)
    return drives


def load_scenarios(scenario_ids, root=DEFAULT_ROOT, cache_dir=DEFAULT_CACHE,
                   refresh=False):
    """Load several scenarios. Set refresh=True after changing loading code."""
    drives = []
    for s in scenario_ids:
        drives += load_scenario(s, root, cache_dir, refresh)
    return drives


# ------------------------------------------------------------------ splitting
def split_drives(drives, test_frac=0.2, seed=0):
    """By-drive split done PER SCENARIO: each scenario keeps ~test_frac of
    its own drives for testing. Returns (train_drives, test_drives)."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for s in sorted({d["scenario"] for d in drives}):
        ds = [d for d in drives if d["scenario"] == s]
        idx = rng.permutation(len(ds))
        n_test = max(1, int(round(test_frac * len(ds))))
        test += [ds[i] for i in idx[:n_test]]
        train += [ds[i] for i in idx[n_test:]]
    return train, test


def split_by_scenario(drives, test_scenarios):
    """Leave-scenario-out / day-night split: drives of test_scenarios go to test."""
    test_scenarios = set(test_scenarios)
    train = [d for d in drives if d["scenario"] not in test_scenarios]
    test = [d for d in drives if d["scenario"] in test_scenarios]
    return train, test


# ------------------------------------------------------------------ checks
def summarize(drives, train=None, test=None):
    print(f"\n{'scen':<6}{'light':<7}{'drives':>7}{'samples':>9}{'min T':>7}"
          f"{'max T':>7}{'dist min':>10}{'dist med':>10}{'dist max':>10}")
    for s in sorted({d["scenario"] for d in drives}):
        ds = [d for d in drives if d["scenario"] == s]
        T = [len(d["powers"]) for d in ds]
        dist = np.concatenate([np.linalg.norm(d["pos"], axis=1) for d in ds])
        print(f"{s:<6}{ds[0]['lighting']:<7}{len(ds):>7}{sum(T):>9}{min(T):>7}"
              f"{max(T):>7}{dist.min():>10.1f}{np.median(dist):>10.1f}{dist.max():>10.1f}")
    total = sum(len(d["powers"]) for d in drives)
    print(f"total: {len(drives)} drives, {total} samples")

    assert all(np.isfinite(d["powers"]).all() for d in drives), "NaN/inf left in powers"
    assert all(np.isfinite(d["pos"]).all() for d in drives), "NaN/inf in positions"
    assert all(d["powers"].shape[1] == 64 for d in drives), "not 64 beams"
    assert len({d["uid"] for d in drives}) == len(drives), "duplicate drive ids"

    if train is not None and test is not None:
        overlap = {d["uid"] for d in train} & {d["uid"] for d in test}
        assert not overlap, f"train/test overlap: {sorted(overlap)}"
        print(f"split: {len(train)} train drives "
              f"({sum(len(d['powers']) for d in train)} samples), "
              f"{len(test)} test drives ({sum(len(d['powers']) for d in test)} samples), "
              f"no overlap")
    print("all checks passed")


if __name__ == "__main__":
    import sys
    import time
    ids = [int(s) for s in sys.argv[1:]] or [31, 32, 33, 34]
    t0 = time.time()
    drives = load_scenarios(ids)
    print(f"loaded in {time.time() - t0:.1f} s")
    train, test = split_drives(drives, test_frac=0.2, seed=0)
    summarize(drives, train, test)