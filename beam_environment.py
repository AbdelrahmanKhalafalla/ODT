"""
beam_env.py -- Overhead-aware beam tracking environment (DeepSense Sc31-34)

Design:
  * Skill:    keep the serving beam aligned while measuring as few of the
              64 beams as possible; generalise across scenarios.
  * Obs:      partial observability -- the agent only sees beams it measured.
              History is carried in the observation (last-known power + age
              per beam) so DQN/PPO can work without frame stacking.
  * Actions:  Discrete(4)  -> 0: monitor (k=1), 1: local +-1 (k=3),
                              2: local +-2 (k=5), 3: full sweep (k=64)
              After measuring, the env switches to the strongest measured beam.
  * Reward:   r = -delta_dB - lam * k / 64
              delta_dB = P_best(dB) - P_selected(dB)  (oracle used in reward only)
  * Episode:  one drive = one episode, starts with a full sweep,
              ends with truncated=True when the drive data runs out.
  * Localization is NOT in the reward: the true position is returned in
    `info["position"]` as a label for an auxiliary prediction head.

Expected input: a list of drives, each a dict with
    "power":    np.ndarray (T, 64)  beam powers, linear scale, NaNs already interpolated
    "position": np.ndarray (T, 2)   user position label (e.g. metres)  [optional]
Build this list from your own data.py loader.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

N_BEAMS = 64
K_PER_ACTION = (1, 3, 5, 64)          # beams measured for actions 0..3
HALF_WIDTH = (0, 1, 2, None)          # search half-width around current beam
EPS = 1e-12


def to_db(p):
    return 10.0 * np.log10(np.maximum(p, EPS))


class BeamTrackingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, drives, lam=0.5, db_ref=None, db_scale=None,
                 max_age=20, random_drive=True):
        """
        drives       : list of dicts (see module docstring)
        lam          : overhead weight lambda in the reward
        db_ref/scale : normalisation constants for powers in dB. Compute them
                       on the TRAINING drives only and pass the same values to
                       the test env (default: computed from `drives`).
        max_age      : age (in steps) at which a stale measurement is capped
        random_drive : True -> reset() picks a random drive;
                       False -> cycles through drives in order (for evaluation)
        """
        super().__init__()
        assert len(drives) > 0
        self.drives = drives
        self.lam = float(lam)
        self.max_age = int(max_age)
        self.random_drive = random_drive
        self._next_drive = 0

        if db_ref is None or db_scale is None:
            all_db = np.concatenate([to_db(d["power"]).ravel() for d in drives])
            db_ref = float(np.mean(all_db))
            db_scale = float(np.std(all_db)) + EPS
        self.db_ref, self.db_scale = db_ref, db_scale

        self.action_space = spaces.Discrete(len(K_PER_ACTION))
        # obs = [last-known power (64) | age (64) | current beam (1)
        #        | steps since sweep (1) | last action one-hot (4)]
        obs_dim = N_BEAMS + N_BEAMS + 1 + 1 + len(K_PER_ACTION)
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)

    # ------------------------------------------------------------------ helpers
    def _measured_beams(self, action):
        if action == 3:
            return np.arange(N_BEAMS)
        h = HALF_WIDTH[action]
        lo, hi = max(0, self.beam - h), min(N_BEAMS - 1, self.beam + h)
        return np.arange(lo, hi + 1)

    def _measure(self, beams):
        p_db = to_db(self.power[self.t, beams])
        self.known_db[beams] = p_db
        self.age += 1
        self.age[beams] = 0
        self.beam = int(beams[np.argmax(p_db)])

    def _obs(self):
        known = np.where(np.isfinite(self.known_db),
                         (self.known_db - self.db_ref) / self.db_scale, 0.0)
        age = np.minimum(self.age, self.max_age) / self.max_age
        last_a = np.zeros(len(K_PER_ACTION))
        last_a[self.last_action] = 1.0
        return np.concatenate([
            known, age,
            [self.beam / (N_BEAMS - 1)],
            [min(self.since_sweep, self.max_age) / self.max_age],
            last_a,
        ]).astype(np.float32)

    def _info(self, k, delta_db):
        oracle = int(np.argmax(self.power[self.t]))
        info = {"t": self.t, "drive": self.drive_idx, "k": k,
                "beam": self.beam, "oracle_beam": oracle,
                "delta_db": delta_db, "top1": self.beam == oracle}
        if "position" in self.drive:
            info["position"] = np.array(self.drive["position"][self.t], dtype=np.float64)
        return info

    # --------------------------------------------------------------------- API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "drive" in options:
            self.drive_idx = int(options["drive"])
        elif self.random_drive:
            self.drive_idx = int(self.np_random.integers(len(self.drives)))
        else:
            self.drive_idx = self._next_drive
            self._next_drive = (self._next_drive + 1) % len(self.drives)

        self.drive = self.drives[self.drive_idx]
        self.power = np.asarray(self.drive["power"], dtype=np.float64)
        self.T = self.power.shape[0]
        assert self.T >= 2 and self.power.shape[1] == N_BEAMS

        self.t = 0
        self.beam = 0
        self.known_db = np.full(N_BEAMS, np.nan)
        self.age = np.full(N_BEAMS, self.max_age, dtype=np.int64)
        self._measure(np.arange(N_BEAMS))          # initial full sweep
        self.since_sweep = 0
        self.last_action = 3
        return self._obs(), self._info(N_BEAMS, 0.0)

    def step(self, action):
        action = int(action)
        assert self.action_space.contains(action)
        self.t += 1                                 # move to next time slot

        beams = self._measured_beams(action)        # around beam from t-1
        self._measure(beams)                        # switch to best measured
        k = len(beams)
        self.since_sweep = 0 if action == 3 else self.since_sweep + 1
        self.last_action = action

        best_db = to_db(self.power[self.t].max())
        sel_db = to_db(self.power[self.t, self.beam])
        delta_db = float(best_db - sel_db)
        reward = -delta_db - self.lam * k / N_BEAMS

        terminated = False                          # no failure state
        truncated = self.t >= self.T - 1            # drive data ran out
        return self._obs(), float(reward), terminated, truncated, self._info(k, delta_db)


# ------------------------------------------------------------------ quick test
if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    rng = np.random.default_rng(0)

    def fake_drive(T=80):
        centre = np.clip(np.cumsum(rng.normal(0.4, 0.6, T)) + 10, 0, 63)
        b = np.arange(N_BEAMS)
        p = np.exp(-0.5 * ((b[None] - centre[:, None]) / 2.0) ** 2) + 1e-3
        return {"power": p * rng.uniform(0.8, 1.2, p.shape),
                "position": rng.normal(size=(T, 2))}

    drives = [fake_drive() for _ in range(5)]
    env = BeamTrackingEnv(drives, lam=0.5)
    check_env(env, skip_render_check=True)
    print("check_env passed")

    for name, policy in [("always monitor", lambda: 0), ("local +-1", lambda: 1),
                         ("always sweep", lambda: 3),
                         ("random", lambda: env.action_space.sample())]:
        R, dl, ks, hits, n = 0, 0, 0, 0, 0
        for d in range(len(drives)):
            env.reset(options={"drive": d})
            done = False
            while not done:
                _, r, term, trunc, info = env.step(policy())
                R += r; dl += info["delta_db"]; ks += info["k"]
                hits += info["top1"]; n += 1
                done = term or trunc
        print(f"{name:15s} reward/step={R/n:7.3f}  dB loss={dl/n:6.2f}  "
              f"beams/step={ks/n:5.1f}  top1={hits/n:.2f}")
