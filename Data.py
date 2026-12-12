"""
Data layer for the DeepSense 6G beam-tracking environment (Sc31-34).

Loads each scenario once, groups samples into drives, repairs NaN beam
powers, converts GPS to metres relative to the base station, and splits
drives into train/test. Each scenario is cached to a pickle so later runs
load in seconds.

Usage:
    from data import load_scenarios, split_drives, save_split, load_split
    drives = load_scenarios([31, 32, 33, 34])
    train, test = split_drives(drives, test_frac=0.2, seed=0)
    save_split(train, test, "splits.json")          # once
    train, test = load_split(drives, "splits.json")  # every later phase

Run directly to check the data (and write splits.json):
    python data.py 31 32 33 34
    python data.py 31 32 33 34 --refresh     # rebuild cache after code changes
"""

import json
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
POWER_FLOOR = 1e-12            # non-positive powers are clipped to this

# expected values from the earlier data audit (warnings only, not asserts)
EXPECTED_DRIVES = {31: 52, 32: 15, 33: 18, 34: 31}
EXPECTED_TOTAL = 18_667
EXPECTED_REPAIRED = 188

_HERE = os.path.dirname(os.path.abspath(__file__))
# datasets in ./Datasets/scenarioXX inside the ODT folder if present,
# otherwise scenarioXX folders next to the ODT folder
DEFAULT_ROOT = (os.path.join(_HERE, "Datasets")
                if os.path.isdir(os.path.join(_HERE, "Datasets"))
                else os.path.dirname(_HERE))
DEFAULT_CACHE = os.path.join(_HERE, "cache")
DEFAULT_SPLIT = os.path.join(_HERE, "splits.json")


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
    drives, n_repaired, n_clipped = [], 0, 0
    for seq_id, g in df.groupby(SEQ_COL):
        g = g.sort_values(TIME_COL)
        powers = np.stack([_read_txt(scenario_dir, p) for p in g[POWER_COL]])
        powers, n_bad = repair_powers(powers)
        n_repaired += n_bad
        nonpos = powers <= 0
        n_clip = int(nonpos.sum())
        n_clipped += n_clip
        powers[nonpos] = POWER_FLOOR
        latlon = np.stack([_read_txt(scenario_dir, p) for p in g[UE_LOC_COL]])
        drives.append({
            "scenario": scenario_id,
            "lighting": LIGHTING.get(scenario_id, "unknown"),
            "seq_id": int(seq_id),
            "uid": (scenario_id, int(seq_id)),
            "rows": g.index.to_numpy(),               # CSV row positions
            "t_idx": g[TIME_COL].to_numpy(),          # sample index (gap check, feature alignment)
            "n_repaired": n_bad,                      # samples with NaN powers repaired
            "n_clipped": n_clip,                      # power entries clipped to POWER_FLOOR
            "powers": powers.astype(np.float32),      # (T, 64) linear
            "pos": latlon_to_xy(latlon, bs_ref).astype(np.float32),  # (T, 2) metres
        })
    print(f"[scenario {scenario_id}] {len(drives)} drives, {len(df)} samples, "
          f"repaired NaN powers in {n_repaired} samples, "
          f"clipped {n_clipped} non-positive power entries")
    return drives


# fields written by _load_scenario_raw; a cache missing any of these is stale
_DRIVE_FIELDS = ("n_repaired", "n_clipped", "t_idx", "powers", "pos", "uid")


def _cache_current(drives):
    return bool(drives) and all(k in drives[0] for k in _DRIVE_FIELDS)


def load_scenario(scenario_id, root=DEFAULT_ROOT, cache_dir=DEFAULT_CACHE,
                  refresh=False):
    """Load one scenario, from cache if available."""
    cache_path = os.path.join(cache_dir, f"scenario{scenario_id}.pkl")
    if not refresh and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            drives = pickle.load(f)
        if _cache_current(drives):
            return drives
        print(f"[scenario {scenario_id}] cache is missing fields, rebuilding")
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
    its own drives for testing. Each scenario has its own RNG seeded by
    (seed, scenario), so a scenario's split does not depend on which other
    scenarios are loaded. Returns (train_drives, test_drives)."""
    train, test = [], []
    for s in sorted({d["scenario"] for d in drives}):
        rng = np.random.default_rng([seed, s])
        ds = sorted((d for d in drives if d["scenario"] == s),
                    key=lambda d: d["seq_id"])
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


def save_split(train, test, path=DEFAULT_SPLIT, meta=None):
    """Write the split as lists of [scenario, seq_id] so every phase uses it."""
    out = {"meta": meta or {},
           "train": sorted([list(d["uid"]) for d in train]),
           "test": sorted([list(d["uid"]) for d in test])}
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"split saved to {path}")


def load_split(drives, path=DEFAULT_SPLIT):
    """Rebuild (train, test) from a saved split file."""
    with open(path) as f:
        sp = json.load(f)
    by_uid = {d["uid"]: d for d in drives}
    train_u = {tuple(u) for u in sp["train"]}
    test_u = {tuple(u) for u in sp["test"]}
    missing = (train_u | test_u) - set(by_uid)
    loaded_scen = {d["scenario"] for d in drives}
    missing = {u for u in missing if u[0] in loaded_scen}
    if missing:
        raise KeyError(f"drives in split file not found in loaded data: {sorted(missing)}")
    train = [by_uid[u] for u in sorted(train_u) if u in by_uid]
    test = [by_uid[u] for u in sorted(test_u) if u in by_uid]
    return train, test


# ------------------------------------------------------------------ checks
def _beam_stats(ds):
    """Best-beam change rate between consecutive steps, and mean dB loss of
    a uniformly random beam against the best beam (exact expectation)."""
    changes, steps, losses = 0, 0, []
    for d in ds:
        p = d["powers"].astype(np.float64)
        best = p.argmax(axis=1)
        changes += int((best[1:] != best[:-1]).sum())
        steps += len(best) - 1
        losses.append(10 * np.log10(p.max(axis=1, keepdims=True) / p).mean(axis=1))
    return changes / max(steps, 1), float(np.concatenate(losses).mean())


def _gaps(ds):
    """Number of drives with gaps in the sample index, and total missing steps."""
    n_drives, n_missing = 0, 0
    for d in ds:
        diff = np.diff(d["t_idx"])
        if (diff > 1).any():
            n_drives += 1
            n_missing += int((diff[diff > 1] - 1).sum())
    return n_drives, n_missing


def summarize(drives, train=None, test=None):
    hdr = (f"\n{'scen':<6}{'light':<7}{'drives':>7}{'samples':>9}{'min T':>7}"
           f"{'max T':>7}{'dist min':>10}{'dist med':>10}{'dist max':>10}"
           f"{'NaN rep':>9}{'clip':>6}{'chg rate':>10}{'rand dB':>9}{'gap drv':>9}{'gap stp':>9}")
    print(hdr)
    for s in sorted({d["scenario"] for d in drives}):
        ds = [d for d in drives if d["scenario"] == s]
        T = [len(d["powers"]) for d in ds]
        dist = np.concatenate([np.linalg.norm(d["pos"], axis=1) for d in ds])
        rep = sum(d["n_repaired"] for d in ds)
        clip = sum(d["n_clipped"] for d in ds)
        chg, rand_db = _beam_stats(ds)
        g_drv, g_stp = _gaps(ds)
        print(f"{s:<6}{ds[0]['lighting']:<7}{len(ds):>7}{sum(T):>9}{min(T):>7}"
              f"{max(T):>7}{dist.min():>10.1f}{np.median(dist):>10.1f}{dist.max():>10.1f}"
              f"{rep:>9}{clip:>6}{chg:>10.3f}{rand_db:>9.2f}{g_drv:>9}{g_stp:>9}")
        if s in EXPECTED_DRIVES and len(ds) != EXPECTED_DRIVES[s]:
            print(f"  WARNING: scenario {s} has {len(ds)} drives, expected {EXPECTED_DRIVES[s]}")

    total = sum(len(d["powers"]) for d in drives)
    total_rep = sum(d["n_repaired"] for d in drives)
    chg, rand_db = _beam_stats(drives)
    print(f"total: {len(drives)} drives, {total} samples, {total_rep} repaired, "
          f"best-beam change rate {chg:.3f}, random-beam loss {rand_db:.2f} dB")
    if set(EXPECTED_DRIVES) <= {d["scenario"] for d in drives}:
        if total != EXPECTED_TOTAL:
            print(f"  WARNING: {total} samples, expected {EXPECTED_TOTAL}")
        if total_rep != EXPECTED_REPAIRED:
            print(f"  WARNING: {total_rep} repaired samples, expected {EXPECTED_REPAIRED}")

    assert all(np.isfinite(d["powers"]).all() for d in drives), "NaN/inf left in powers"
    assert all(np.isfinite(d["pos"]).all() for d in drives), "NaN/inf in positions"
    assert all(d["powers"].shape[1] == 64 for d in drives), "not 64 beams"
    assert all((d["powers"] > 0).all() for d in drives), "non-positive powers left"
    assert len({d["uid"] for d in drives}) == len(drives), "duplicate drive ids"

    if train is not None and test is not None:
        overlap = {d["uid"] for d in train} & {d["uid"] for d in test}
        assert not overlap, f"train/test overlap: {sorted(overlap)}"
        print(f"\nsplit: {len(train)} train drives "
              f"({sum(len(d['powers']) for d in train)} samples), "
              f"{len(test)} test drives ({sum(len(d['powers']) for d in test)} samples), "
              f"no overlap")
        print(f"{'scen':<6}{'test drives':>12}{'test samples':>14}{'test frac':>11}")
        for s in sorted({d["scenario"] for d in drives}):
            n_all = sum(len(d["powers"]) for d in drives if d["scenario"] == s)
            te = [d for d in test if d["scenario"] == s]
            n_te = sum(len(d["powers"]) for d in te)
            print(f"{s:<6}{len(te):>12}{n_te:>14}{n_te / n_all:>11.3f}")
    print("all checks passed")


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", type=int, default=[31, 32, 33, 34])
    ap.add_argument("--refresh", action="store_true", help="rebuild the cache")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="folder holding scenarioXX")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--split-out", default=DEFAULT_SPLIT)
    args = ap.parse_args()

    t0 = time.time()
    drives = load_scenarios(args.ids, root=args.root, refresh=args.refresh)
    print(f"loaded in {time.time() - t0:.1f} s")
    train, test = split_drives(drives, test_frac=args.test_frac, seed=args.seed)
    summarize(drives, train, test)
    save_split(train, test, args.split_out,
               meta={"seed": args.seed, "test_frac": args.test_frac,
                     "scenarios": sorted({d["scenario"] for d in drives})})