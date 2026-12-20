"""STEP 1: Data audit. Run FIRST. Prints a trust-but-verify summary per scenario.

Usage:  python audit_dataset.py [--root PATH]
"""

import argparse
import os
import numpy as np

from config import CFG
import deepsense_io as io


def audit_scenario(root, scenario):
    folder = io.scenario_dir(root, scenario)
    print(f"\n=== scenario{scenario} ({folder}) ===")
    if not os.path.isdir(folder):
        print("  MISSING directory")
        return None

    power = io.load_power(folder)
    gps = io.load_gps(folder)
    radar, radar_files = io.load_radar(folder, load=False)
    lidar, lidar_files = io.load_lidar(folder, load=False)

    n = power.shape[1] if power is not None else (
        len(gps["lat"]) if gps is not None else 0)
    print(f"  samples (best estimate): {n}")
    print(f"  power matrix : {'OK ' + str(power.shape) if power is not None else 'MISSING'}")
    print(f"  gps          : {'OK ' + str(len(gps['lat'])) + ' pts' if gps is not None else 'MISSING'}")
    print(f"  radar files  : {len(radar_files) if radar_files else 0}")
    print(f"  lidar files  : {len(lidar_files) if lidar_files else 0}")

    if power is not None:
        bb = io.best_beam(power)
        vals, counts = np.unique(bb, return_counts=True)
        print(f"  best-beam argmax: {len(vals)} distinct beams used")
        print(f"    top-5 beams : {[(int(v), int(c)) for v, c in
                                 sorted(zip(vals, counts), key=lambda x: -x[1])[:5]]}")
        print(f"    power range : [{np.nanmin(power):.2f}, {np.nanmax(power):.2f}]")
        nan_cols = np.isnan(power).any(axis=0)
        relab = int((np.argmax(power, axis=0) != bb).sum())
        print(f"    NaN samples : {int(nan_cols.sum())} (relabeled via nanargmax: {relab})")

    if gps is not None and power is not None:
        if len(gps["lat"]) == power.shape[1]:
            print("  gps/power sample counts MATCH")
        else:
            print(f"  MISMATCH: gps has {len(gps['lat'])}, power has {power.shape[1]}")

    # list the folder so you can fix filename patterns in deepsense_io.py
    files = sorted(os.listdir(folder))
    print(f"  folder contains {len(files)} files; first 12:")
    for f in files[:12]:
        print(f"    {f}")
    return {"n": n, "power": power is not None, "gps": gps is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG.data_root)
    args = ap.parse_args()
    print(f"Auditing combined DeepSense 31-34 at: {args.root}")
    results = {}
    for s in CFG.scenarios:
        results[s] = audit_scenario(args.root, s)
    print("\n=== SUMMARY ===")
    print(f"{'scenario':<10}{'samples':>10}{'power':>8}{'gps':>6}")
    for s, r in results.items():
        if r:
            print(f"{s:<10}{r['n']:>10}{str(r['power']):>8}{str(r['gps']):>6}")
        else:
            print(f"{s:<10}{'-':>10}")
    print("\nChecklist before preprocessing:")
    print(" [ ] all four scenarios have power + gps")
    print(" [ ] sample counts consistent within each scenario")
    print(" [ ] filename patterns in deepsense_io.py match your folders")
    print(" [ ] look at beam-usage histogram: how skewed is the beam distribution?")


if __name__ == "__main__":
    main()