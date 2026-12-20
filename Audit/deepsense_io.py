"""Raw-file IO for DeepSense 6G style folders (scenarios 31-34, V2I unit1).

DeepSense layouts differ slightly per scenario family. This module centralizes
loading and handles the common cases:
  - .mat saved as v5/v7      -> scipy.io.loadmat
  - .mat saved as v7.3       -> h5py
  - GPS in .json             -> list of dicts per sample
TODO: verify exact file names in YOUR combined dataset with audit_dataset.py
      and adjust the FILENAME patterns below.
"""

import json
import os
import glob
import numpy as np

try:
    import h5py
except ImportError:
    h5py = None
from scipy.io import loadmat

# ---------------------------------------------------------------- file patterns
# Common DeepSense V2I unit1 naming (VERIFY against your folders!):
POWER_PATTERNS = ["unit1_BeamSpaceMISO_rx_pwr_64.mat", "unit1_*_rx_pwr_64.mat"]
GPS_PATTERNS = ["unit1_gps_.json", "unit1_gps.json", "*gps*.json"]
RADAR_PATTERNS = ["unit1_radar_*.mat", "unit1_radar[0-9]*.mat"]
LIDAR_PATTERNS = ["unit1_lidar*.mat"]
IMAGE_PATTERNS = ["unit1_image*.mat", "unit1_image*.jpg", "*.jpg"]


def _find(folder, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(folder, pat)))
        if hits:
            return hits
    return []


def _load_mat(path):
    """Return the array payload of a .mat file, handling v5/v7 and v7.3."""
    try:
        m = loadmat(path)
        keys = [k for k in m.keys() if not k.startswith("__")]
        if len(keys) >= 1:
            return m[keys[0]]
        return None
    except NotImplementedError:
        # v7.3 (HDF5-based)
        if h5py is None:
            raise RuntimeError("v7.3 mat found but h5py not installed: pip install h5py")
        with h5py.File(path, "r") as f:
            keys = [k for k in f.keys() if not k.startswith("#")]
            arr = f[keys[0]][()]
            return np.array(arr).T if arr.ndim >= 1 else arr


def load_power(folder, expected_n=None):
    """Load the 64 x N receive-power matrix (beam x sample). Returns (64, N)."""
    files = _find(folder, POWER_PATTERNS)
    if not files:
        return None
    p = _load_mat(files[0])
    if p is None:
        return None
    p = np.asarray(p, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[0] != 64 and p.shape[1] == 64:
        p = p.T  # orient as (64, N)
    if expected_n is not None and p.shape[1] != expected_n:
        print(f"  [warn] {folder}: power has {p.shape[1]} samples, expected {expected_n}")
    return p


def load_gps(folder):
    """Load GPS json -> dict with arrays lat, lon, timestamps (length N)."""
    files = _find(folder, GPS_PATTERNS)
    if not files:
        return None
    with open(files[0], "r") as f:
        recs = json.load(f)
    if isinstance(recs, dict):  # some versions wrap in a dict
        for v in recs.values():
            if isinstance(v, list):
                recs = v
                break
    lat = np.array([r["latitude"] for r in recs], dtype=np.float64)
    lon = np.array([r["longitude"] for r in recs], dtype=np.float64)
    ts = np.array([r.get("timestamp", r.get("time", i)) for i, r in enumerate(recs)],
                  dtype=np.float64)
    out = {"lat": lat, "lon": lon, "timestamp": ts}
    for k in ("index", "seq_index"):   # present in combine_deepsense.py output
        if recs and k in recs[0]:
            out[k] = np.array([r[k] for r in recs], dtype=np.int64)
    return out


def _manifest_paths(folder, column):
    """Paths to per-sample files listed in the combined manifest.csv (the heavy
    radar/lidar/camera files are referenced there instead of being copied)."""
    path = os.path.join(folder, "manifest.csv")
    if not os.path.exists(path):
        return []
    import pandas as pd
    return pd.read_csv(path, usecols=[column])[column].tolist()


def _load_array(fpath):
    return np.load(fpath) if fpath.endswith(".npy") else _load_mat(fpath)


def load_radar(folder, expected_n=None, load=True):
    """Load radar range-azimuth maps -> list of (R, A) arrays, length N.
    load=False returns only the file list (radar is ~6 GB per scenario)."""
    files = _find(folder, RADAR_PATTERNS) or _manifest_paths(folder, "unit1_radar")
    if not files:
        return None, None
    if not load:
        return None, files
    maps = []
    for fpath in files:
        arr = _load_array(fpath)
        if arr is None:
            continue
        maps.append(np.asarray(arr, dtype=np.float32))
    return maps, files


def load_lidar(folder, expected_n=None, load=True):
    """Load LiDAR point clouds -> list of (P, 3+) arrays, length N.
    Uses the .npy copies in lidar_npy/ when listed via the manifest."""
    files = _find(folder, LIDAR_PATTERNS)
    if not files:
        files = [p.replace("lidar_data", "lidar_npy", 1).replace(".ply", ".npy")
                 for p in _manifest_paths(folder, "unit1_lidar")]
    if not files:
        return None, None
    if not load:
        return None, files
    clouds = []
    for fpath in files:
        arr = _load_array(fpath)
        if arr is None:
            continue
        clouds.append(np.asarray(arr, dtype=np.float32))
    return clouds, files


def best_beam(power_matrix):
    """NaN-aware argmax over the 64-beam axis -> (N,) best beam indices.

    Some raw DeepSense mmWave files contain NaN entries; plain np.argmax picks
    the NaN (as the official unit1_beam labels do for ~1% of samples), so we
    use nanargmax to label with the strongest *measured* beam instead."""
    return np.nanargmax(power_matrix, axis=0).astype(np.int64)


def fill_nan_power(power_matrix):
    """Replace NaN entries with that sample's minimum measured power."""
    p = np.array(power_matrix, dtype=np.float64, copy=True)
    col_min = np.nanmin(p, axis=0)
    r, c = np.where(np.isnan(p))
    p[r, c] = col_min[c]
    return p


def power_nan_mask(power_matrix):
    """(N,) bool mask: True where a sample's 64-beam power vector has any NaN."""
    return np.isnan(power_matrix).any(axis=0)


def load_manifest(folder):
    """Load the combined per-sample manifest.csv as a DataFrame (or None)."""
    path = os.path.join(folder, "manifest.csv")
    if not os.path.exists(path):
        return None
    import pandas as pd
    return pd.read_csv(path)


def load_bs_location(folder):
    """Load unit1_bs_location.json -> {"latitude": .., "longitude": ..} (or None)."""
    path = os.path.join(folder, "unit1_bs_location.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def scenario_dir(root, scenario):
    return os.path.join(root, f"scenario{scenario}")