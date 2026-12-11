"""
Gymnasium environment for beam tracking with adaptive measurement overhead
on DeepSense 6G Sc31-34 (action space A: the agent chooses only the budget).

One episode = one drive. At each step the agent picks a measurement budget
k from `budgets`:
    k = 1      monitor the previous serving beam
    k = 3, 5   local search: window of k beams centred on the previous beam
               (shifted, not truncated, at the codebook edges)
    k = 64     full sweep
The strongest measured beam becomes the serving beam.

Reward:  r_t = -Delta_t - lam * k_t / 64,
         Delta_t = 10 log10(P_best,t / P_serving,t)   [dB, >= 0]

Observation (flat, float32), built from what the agent measured at the step
just played:
    meas_db  (64)  normalised dB power of measured beams, 0 elsewhere
    mask     (64)  1 for measured beams
    prev_k   (len(budgets))  one-hot of the budget just used
    tau      (1)   steps since last full sweep / TAU_CAP, clipped to 1
    prev_b   (1)   serving beam / 63
GPS is never in the observation; the position label is in info["pos"].

Usage:
    from data import load_scenarios, load_split
    from beam_env import BeamTrackingEnv, power_stats
    drives = load_scenarios([31, 32, 33, 34])
    train, test = load_split(drives)
    mu, sigma = power_stats(train)
    env = BeamTrackingEnv(train, mu=mu, sigma=sigma)

Run directly for the environment checks:
    python beam_env.py
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

N_BEAMS = 64
TAU_CAP = 50.0
OBS_CLIP = 10.0   # normalised dB values are clipped to +/- OBS_CLIP


def power_stats(drives):
    """Mean and std of beam power in dB over all samples of the given drives.
    Compute on TRAINING drives only and pass to every env (train and test)."""
    db = np.concatenate([10 * np.log10(d["powers"].astype(np.float64)).ravel()
                         for d in drives])
    return float(db.mean()), float(db.std())


def measure_set(prev_beam, k, n_beams=N_BEAMS):
    """Beam indices measured with budget k around prev_beam.
    The window is shifted at the edges so exactly k beams are measured."""
    if k >= n_beams:
        return np.arange(n_beams)
    if k == 1:
        return np.array([prev_beam])
    start = prev_beam - k // 2
    start = min(max(start, 0), n_beams - k)
    return np.arange(start, start + k)


class BeamTrackingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, drives, budgets=(1, 64), lam=1.0, outage_db=3.0,
                 mu=None, sigma=None, random_drive=True):
        super().__init__()
        if len(drives) == 0:
            raise ValueError("no drives given")
        self.drives = drives
        self.budgets = tuple(int(b) for b in budgets)
        self.lam = float(lam)
        self.outage_db = float(outage_db)
        self.random_drive = random_drive
        if mu is None or sigma is None:
            mu, sigma = power_stats(drives)  # fine for train env; pass train stats to test env
        self.mu, self.sigma = float(mu), float(sigma)

        self.n_budgets = len(self.budgets)
        self.obs_dim = 2 * N_BEAMS + self.n_budgets + 2
        self.action_space = spaces.Discrete(self.n_budgets)
        self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, (self.obs_dim,), np.float32)

        self._next_drive = 0   # for sequential drive order (evaluation)
        self.drive = None

    # ------------------------------------------------------------ internals
    def _apply_measurement(self, k):
        """Measure with budget k at the current step t; update state.
        Returns (serving, best, delta_db)."""
        p = self.powers[self.t]
        beams = measure_set(self.prev_beam, k)
        serving = int(beams[np.argmax(p[beams])])
        best = int(np.argmax(p))
        delta_db = float(10 * np.log10(p[best] / p[serving]))

        self.meas_db[:] = 0.0
        self.mask[:] = 0.0
        self.meas_db[beams] = np.clip((10 * np.log10(p[beams]) - self.mu) / self.sigma,
                                      -OBS_CLIP, OBS_CLIP)
        self.mask[beams] = 1.0
        self.prev_k = k
        self.prev_beam = serving
        self.tau = 0 if k >= N_BEAMS else self.tau + 1
        return serving, best, delta_db

    def _obs(self):
        k_onehot = np.zeros(self.n_budgets, np.float32)
        k_onehot[self.budgets.index(self.prev_k)] = 1.0
        return np.concatenate([
            self.meas_db, self.mask, k_onehot,
            [min(self.tau / TAU_CAP, 1.0)],
            [self.prev_beam / (N_BEAMS - 1)],
        ]).astype(np.float32)

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "drive_idx" in options:
            idx = int(options["drive_idx"])
        elif self.random_drive:
            idx = int(self.np_random.integers(len(self.drives)))
        else:
            idx = self._next_drive
            self._next_drive = (self._next_drive + 1) % len(self.drives)
        self.drive_idx = idx
        self.drive = self.drives[idx]
        self.powers = self.drive["powers"]
        self.T = len(self.powers)

        self.meas_db = np.zeros(N_BEAMS, np.float32)
        self.mask = np.zeros(N_BEAMS, np.float32)
        self.prev_beam = 0
        self.tau = 0

        # forced initial sweep at t = 0 (not an agent action, not rewarded);
        # the agent's first decision is for t = 1
        self.t = 0
        if N_BEAMS not in self.budgets:
            raise ValueError("budgets must include 64 for the initial sweep")
        self._apply_measurement(N_BEAMS)
        self.t = 1
        info = {"scenario": self.drive["scenario"], "uid": self.drive["uid"],
                "T": self.T, "pos": self.drive["pos"][0].copy()}
        return self._obs(), info

    def step(self, action):
        if self.drive is None:
            raise RuntimeError("call reset() first")
        if self.t >= self.T:
            raise RuntimeError("episode has ended; call reset()")
        k = self.budgets[int(action)]
        t = self.t
        serving, best, delta_db = self._apply_measurement(k)
        reward = -delta_db - self.lam * k / N_BEAMS

        info = {"t": t, "k": k, "serving": serving, "best": best,
                "delta_db": delta_db, "outage": delta_db > self.outage_db,
                "pos": self.drive["pos"][t].copy(), "scenario": self.drive["scenario"],
                "uid": self.drive["uid"]}
        self.t += 1
        terminated = self.t >= self.T
        return self._obs(), float(reward), terminated, False, info


# ---------------------------------------------------------------- checks
def run_policy(env, policy, drive_indices):
    """Play every drive in drive_indices with policy(obs, env) -> action.
    Returns a list of per-step info dicts with the reward added."""
    log = []
    for i in drive_indices:
        obs, _ = env.reset(options={"drive_idx": i})
        done = False
        while not done:
            a = policy(obs, env)
            obs, r, done, _, info = env.step(a)
            info["reward"] = r
            log.append(info)
    return log


def _per_scenario(log, key):
    out = {}
    for s in sorted({x["scenario"] for x in log}):
        out[s] = float(np.mean([x[key] for x in log if x["scenario"] == s]))
    return out


def run_checks(drives, budgets=(1, 64), lam=1.0):
    from gymnasium.utils.env_checker import check_env
    rng = np.random.default_rng(0)

    # 0. measure_set
    assert list(measure_set(22, 3)) == [21, 22, 23]
    assert list(measure_set(0, 3)) == [0, 1, 2]
    assert list(measure_set(63, 5)) == [59, 60, 61, 62, 63]
    assert list(measure_set(10, 1)) == [10]
    assert len(measure_set(5, 64)) == 64
    print("0. measure_set: ok")

    env = BeamTrackingEnv(drives, budgets=budgets, lam=lam)
    check_env(env.unwrapped, skip_render_check=True)
    print("1. check_env: ok")

    idx = range(len(drives))
    sweep_a = budgets.index(64)
    mon_a = budgets.index(1)

    log = run_policy(env, lambda o, e: sweep_a, idx)
    d = np.array([x["delta_db"] for x in log])
    r = np.array([x["reward"] for x in log])
    assert np.allclose(d, 0), "sweep should give Delta = 0"
    assert np.allclose(r, -lam), "sweep should give r = -lam"
    print(f"2. always sweep: Delta = 0 on all {len(d)} steps, r = {-lam}: ok")

    log = run_policy(env, lambda o, e: mon_a, idx)
    print("3. always monitor (mean Delta dB, outage fraction) per scenario:")
    dm, om = _per_scenario(log, "delta_db"), _per_scenario(log, "outage")
    for s in dm:
        print(f"   scenario {s}: Delta {dm[s]:.2f} dB, outage {om[s]:.3f}")

    log = run_policy(env, lambda o, e: int(rng.integers(len(budgets))), idx)
    dr = _per_scenario(log, "delta_db")
    ks = np.array([x["k"] for x in log])
    print("4. random budgets (mean Delta dB) per scenario: "
          + ", ".join(f"{s}: {v:.2f}" for s, v in dr.items()))
    print(f"   beams measured per step {ks.mean():.1f} "
          f"(expected {np.mean(budgets):.1f}), total {ks.sum()}")
    for s in dr:
        assert dr[s] <= dm[s] + 1e-9, f"scenario {s}: random worse than monitor"
    print("all environment checks passed")


if __name__ == "__main__":
    from Data import load_scenarios, load_split
    drives = load_scenarios([31, 32, 33, 34])
    train, test = load_split(drives)
    run_checks(train)