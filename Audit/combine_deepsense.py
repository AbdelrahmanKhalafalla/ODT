"""Combine the raw DeepSense 6G scenarios 31-34 into the layout the Audit
pipeline expects (see config.py / deepsense_io.py).

Raw layout (per scenario):
    scenarioXX/scenarioXX_dev.csv
    scenarioXX/unit1/mmWave_data/mmWave_power_<i>.txt   (64 values each)
    scenarioXX/unit2/GPS_data/GPS_location_<i>.txt      (lat, lon)
    scenarioXX/unit1/GPS_data/gps_location.txt          (BS lat, lon)
    scenarioXX/unit1/{radar_data,lidar_data,lidar_npy,camera_data}/...

Combined layout written to <out>/scenarioXX/:
    unit1_BeamSpaceMISO_rx_pwr_64.mat   'rx_pwr' (64, N), rows ordered as the dev csv
    unit1_gps.json                      list of N dicts (latitude, longitude, timestamp, ...)
    unit1_bs_location.json              base-station lat/lon
    manifest.csv                        dev csv + absolute paths to radar/lidar/camera
                                        (heavy modalities are referenced, not copied)
and <out>/all_scenarios.csv with every sample from all four scenarios.

Usage:  python combine_deepsense.py [--raw ../..] [--out ../../combined_deepsense]
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RAW = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_OUT = os.path.join(DEFAULT_RAW, "combined_deepsense")
SCENARIOS = ("31", "32", "33", "34")
PATH_COLS = ("unit1_rgb", "unit1_pwr_60ghz", "unit1_lidar", "unit1_radar",
             "unit1_loc", "unit2_loc")


def ts_to_seconds(ts):
    """'HH:MM:SS-ffffff' -> seconds since midnight (float)."""
    hms, frac = ts.split("-")
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s + int(frac) / 10 ** len(frac)


def read_vec(path):
    return np.loadtxt(path, dtype=np.float64).ravel()


def combine_scenario(raw_root, out_root, sc):
    src = os.path.join(raw_root, f"scenario{sc}")
    dst = os.path.join(out_root, f"scenario{sc}")
    os.makedirs(dst, exist_ok=True)
    df = pd.read_csv(os.path.join(src, f"scenario{sc}_dev.csv"))
    print(f"scenario{sc}: {len(df)} samples")

    # absolute paths so the manifest works from anywhere
    for c in PATH_COLS:
        df[c] = df[c].map(lambda p: os.path.normpath(os.path.join(src, p)))
    missing = {c: int((~df[c].map(os.path.exists)).sum()) for c in PATH_COLS}
    if any(missing.values()):
        print(f"  [warn] missing files: {missing}")

    # power matrix (64, N)
    power = np.stack([read_vec(p) for p in df["unit1_pwr_60ghz"]], axis=1)
    assert power.shape[0] == 64, power.shape
    # NaN-aware labels: official unit1_beam picks NaN beams in ~1% of samples
    best = np.nanargmax(power, axis=0)
    relabeled = best != df["unit1_beam"].values - 1
    print(f"  power {power.shape}; NaN samples {int(np.isnan(power).any(0).sum())}; "
          f"relabeled {int(relabeled.sum())} via nanargmax")
    savemat(os.path.join(dst, "unit1_BeamSpaceMISO_rx_pwr_64.mat"),
            {"rx_pwr": power}, do_compression=True)

    # UE GPS per sample
    ue = np.stack([read_vec(p)[:2] for p in df["unit2_loc"]])
    ts = df["time_stamp"].map(ts_to_seconds).values
    recs = []
    for i, row in enumerate(df.itertuples(index=False)):
        recs.append({
            "index": int(row.index),
            "seq_index": int(row.seq_index),
            "latitude": float(ue[i, 0]),
            "longitude": float(ue[i, 1]),
            "timestamp": float(ts[i]),
            "time_stamp": row.time_stamp,
            "speed_kmph": None if pd.isna(row.unit2_spd_over_grnd_kmph)
                          else float(row.unit2_spd_over_grnd_kmph),
            "interpolated": int(row.unit2_interpolated_position),
            "beam": int(best[i]),              # 0-indexed, nanargmax
        })
    with open(os.path.join(dst, "unit1_gps.json"), "w") as f:
        json.dump(recs, f)

    bs = read_vec(df["unit1_loc"].iloc[0])[:2]
    with open(os.path.join(dst, "unit1_bs_location.json"), "w") as f:
        json.dump({"latitude": float(bs[0]), "longitude": float(bs[1])}, f)

    df.insert(0, "scenario", int(sc))
    df["unit2_lat"], df["unit2_lon"] = ue[:, 0], ue[:, 1]
    df["timestamp_s"] = ts
    df["beam_0idx"] = best                    # 0-indexed, nanargmax
    df["beam_relabeled"] = relabeled.astype(int)
    df.to_csv(os.path.join(dst, "manifest.csv"), index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    frames = [combine_scenario(args.raw, args.out, s) for s in SCENARIOS]
    alldf = pd.concat(frames, ignore_index=True)
    alldf.to_csv(os.path.join(args.out, "all_scenarios.csv"), index=False)
    print(f"\nCombined {len(alldf)} samples -> {args.out}")
    print(alldf.groupby("scenario").size().to_string())


if __name__ == "__main__":
    main()
