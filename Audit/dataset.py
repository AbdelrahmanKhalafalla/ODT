"""PyTorch datasets.

BeamTrackingDataset : supervised, yields (context features -> best beam).
DTSequenceDataset   : Decision Transformer, yields (rtg, state, action) windows.

State tokens per step t (concatenated, antenna-array-independent in spirit:
never raw antenna-domain data, only measurement-domain features):
    [normalized power history (64), previous beam index (one-hot),
     gps delta since previous step (2), dt (1)]
Action: best beam index in [0, 64).
Return-to-go: discounted sum of future rewards (reward defined in rewards.py,
but a simple power-minus-overhead proxy is computed here for the DT).
"""

import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset

from config import CFG


def load_traj(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def default_reward(power_t, best_t, overhead=0.0, alpha=0.4):
    """Simple proxy reward until rewards.py is wired in:
    alpha * normalized achieved power at best beam - (1-alpha) * overhead."""
    achieved = power_t[best_t]
    return alpha * achieved - (1.0 - alpha) * overhead


class _WindowIndex:
    """Maps a flat window index -> (trajectory, start). Trajectories shorter
    than context_len contribute zero windows (they are skipped, not negative)."""

    def _build_index(self):
        counts = [max(0, len(t["best"]) - self.context_len + 1) for t in self.cache]
        self._offsets = np.cumsum([0] + counts)

    def __len__(self):
        return int(self._offsets[-1])

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        ti = int(np.searchsorted(self._offsets, idx, side="right")) - 1
        return self._make_window(self.cache[ti], idx - int(self._offsets[ti]))


class BeamTrackingDataset(_WindowIndex, Dataset):
    """Supervised windows for the Step-3 baseline transformer."""

    def __init__(self, traj_paths, context_len=None):
        self.paths = traj_paths
        self.context_len = context_len or CFG.context_len
        self.cache = [load_traj(p) for p in self.paths]
        self._build_index()

    def _make_window(self, t, s):
        e = s + self.context_len
        power = torch.tensor(t["power"][s:e], dtype=torch.float32)        # (L, 64)
        gps = torch.tensor(t["gps"][s:e], dtype=torch.float32)            # (L, 2)
        best = torch.tensor(t["best"][s:e], dtype=torch.long)             # (L,)
        prev = torch.zeros_like(best)
        prev[1:] = best[:-1]
        prev_onehot = torch.nn.functional.one_hot(prev, CFG.num_beams).float()
        dgps = torch.zeros(self.context_len, 2)
        dgps[1:] = gps[1:] - gps[:-1]
        # The label best[-1] is the argmax of power[-1], so the power sweep at
        # the target step must not be visible to the model (label leakage).
        # Keep it aside for evaluating the power loss, and zero it in the input.
        target_power = power[-1].clone()                                  # (64,)
        power[-1] = 0.0
        x = torch.cat([power, prev_onehot, dgps], dim=-1)                 # (L, 130)
        y = best[-1]                                                      # predict last best beam
        return x, y, target_power


class DTSequenceDataset(_WindowIndex, Dataset):
    """Decision Transformer windows: (rtg, state tokens, actions)."""

    def __init__(self, traj_paths, context_len=None, gamma=None):
        self.paths = traj_paths
        self.context_len = context_len or CFG.context_len
        self.gamma = gamma or CFG.gamma
        self.cache = []
        for p in self.paths:
            t = load_traj(p)
            T = len(t["best"])
            # per-step reward proxy and return-to-go
            r = np.array([default_reward(t["power"][i], t["best"][i])
                          for i in range(T)], dtype=np.float32)
            rtg = np.zeros(T, dtype=np.float32)
            acc = 0.0
            for i in range(T - 1, -1, -1):
                acc = r[i] + self.gamma * acc
                rtg[i] = acc
            t["rtg"] = rtg
            self.cache.append(t)
        self._build_index()

    def _make_window(self, t, s):
        e = s + self.context_len
        power = torch.tensor(t["power"][s:e], dtype=torch.float32)
        gps = torch.tensor(t["gps"][s:e], dtype=torch.float32)
        best = torch.tensor(t["best"][s:e], dtype=torch.long)
        rtg = torch.tensor(t["rtg"][s:e], dtype=torch.float32)
        prev = torch.zeros_like(best)
        prev[1:] = best[:-1]
        prev_onehot = torch.nn.functional.one_hot(prev, CFG.num_beams).float()
        dgps = torch.zeros(self.context_len, 2)
        dgps[1:] = gps[1:] - gps[:-1]
        state = torch.cat([power, prev_onehot, dgps], dim=-1)             # (L, 130)
        return rtg, state, best, gps                                      # gps: localization target (L, 2)


def make_loaders(batch_size=None, num_workers=2):
    """Build train/val/test loaders from splits.json."""
    batch_size = batch_size or CFG.batch_size
    with open(os.path.join(CFG.out_dir, "splits.json")) as f:
        splits = json.load(f)
    mk = lambda paths, shuf, ds_cls: torch.utils.data.DataLoader(
        ds_cls(paths), batch_size=batch_size, shuffle=shuf,
        num_workers=num_workers, drop_last=shuf)
    return {
        "train": mk(splits["train"], True, BeamTrackingDataset),
        "val": mk(splits["val"], False, BeamTrackingDataset),
        "test": mk(splits["test"], False, BeamTrackingDataset),
        "train_dt": mk(splits["train"], True, DTSequenceDataset),
        "val_dt": mk(splits["val"], False, DTSequenceDataset),
        "test_dt": mk(splits["test"], False, DTSequenceDataset),
    }