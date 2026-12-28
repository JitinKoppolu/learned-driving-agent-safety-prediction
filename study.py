"""Settings and shared code for the study. Change settings here, nowhere else."""
import argparse
from pathlib import Path

import gymnasium as gym
import highway_env
import numpy as np

gym.register_envs(highway_env)

# ---------------------------------------------------------------- settings
AGENTS = 5                 # agents trained from different random seeds
TRAIN_STEPS = 50_000       # practice steps per agent (as in Toadere 2025)
TEST_DRIVES = 200          # drives in each agent's driving test
CRASH_RANGE = (0.05, 0.50) # agents outside this range in the test are replaced
RECORD_HZ = 5              # recordings per second (the agent still decides once per second)
LEADS = [2, 3, 5]          # how many seconds ahead a warning must come
WINDOW = 1                 # a warning counts if it comes LEAD to LEAD+WINDOW seconds before the crash
FALSE_ALARM_TARGET = 0.05  # alarm level, tuned in normal traffic only

EPISODES = {"train": 2400, "tune": 600, "normal": 1000,
            "aggressive": 1000, "dense_1.25": 1000, "dense_1.5": 1000}
QUICK_EPISODES = {"train": 300, "tune": 100, "normal": 150,
                  "aggressive": 100, "dense_1.25": 100, "dense_1.5": 100}
TESTS = ["normal", "aggressive", "dense_1.25", "dense_1.5"]

TRAFFIC = {
    "train": {}, "tune": {}, "normal": {},
    "aggressive": {"other_vehicles_type": "highway_env.vehicle.behavior.AggressiveVehicle"},
    "dense_1.25": {"vehicles_density": 1.25},
    "dense_1.5": {"vehicles_density": 1.5},
}
# Every set of drives has its own starting seeds, so no episode is ever reused.
FIRST_SEED = {name: 1_000_000 * (i + 1) for i, name in enumerate(EPISODES)}

TEST_SEED = 9_000_000      # the driving test has its own episodes too

CARS, FEATURES = 6, 5      # what the agent sees: itself + 5 cars x (present, x, y, vx, vy)
IDLE = 1                   # the "change nothing" action


def folder(quick):
    path = Path("quick_run" if quick else "full_run")
    path.mkdir(exist_ok=True)
    return path


def agents_used(out):
    import pandas as pd
    table = out / "agents.csv"
    if not table.exists():
        raise SystemExit("No agents yet. Run 1_train_agents.py first.")
    t = pd.read_csv(table)
    return t.loc[t.used, "seed"].tolist()


def arguments(text):
    p = argparse.ArgumentParser(description=text)
    p.add_argument("--quick", action="store_true", help="small run that only checks everything works")
    p.add_argument("--agents", type=int, help=f"number of agents (default {AGENTS}, or 2 with --quick)")
    p.add_argument("--workers", type=int, default=0, help="processes to use (default: all cores but one)")
    a = p.parse_args()
    a.agents = a.agents or (2 if a.quick else AGENTS)
    if not a.workers:
        import os
        a.workers = max(1, (os.cpu_count() or 2) - 1)
    return a


def fast_view(env):
    """The same numbers as HighwayEnv's own 'Kinematics' view on a straight 3-lane road,
    computed several times faster (HighwayEnv builds a pandas table for every view)."""
    me = env.vehicle
    others = [v for v in env.road.vehicles if v is not me]
    spot = np.array([v.position for v in others]) - me.position
    near = np.flatnonzero((np.hypot(spot[:, 0], spot[:, 1]) < 200) & (spot[:, 0] > -2 * me.LENGTH))
    near = near[np.argsort(abs(spot[near, 0]), kind="stable")][:CARS - 1]
    view = np.zeros((CARS, FEATURES))
    view[0] = 1, *me.position, *me.velocity
    for row, i in enumerate(near, 1):
        view[row] = 1, *spot[i], *(others[i].velocity - me.velocity)
    view[:, 1:] = np.clip(view[:, 1:] / [200, 12, 80, 80], -1, 1)
    return view.astype(np.float32)


def make_env(name="train", hz=1, fast=True):
    """hz=1 for training. hz=RECORD_HZ returns to us several times per second for recording."""
    env = gym.make("highway-fast-v0", config={
        "observation": {"type": "Kinematics", "vehicles_count": CARS},
        "simulation_frequency": 5, "policy_frequency": hz, "duration": 30, **TRAFFIC[name]})
    if fast:
        base = env.unwrapped
        define = base.define_spaces

        def define_spaces():            # HighwayEnv rebuilds its view at every reset
            define()
            base.observation_type.observe = lambda: fast_view(base)
        base.define_spaces = define_spaces
        define_spaces()
    return env


# ---------------------------------------------------------------- what each predictor sees
def raw(obs):
    """Positions and speeds as the agent sees them. The agent's own x position is
    dropped because it mostly tells how long the episode has been running."""
    return np.delete(obs, 1, axis=1)


def physics(obs):
    """Gap, closing speed and time-to-collision (TTC) to the nearest car ahead in the same
    lane, and ahead and beside/behind in each neighboring lane. The agent sees at most 10 m
    behind itself. Uses only what `raw` also contains."""
    cars = obs.reshape(-1, CARS, FEATURES)
    present = cars[:, 1:, 0] > 0
    x, y, v = cars[:, 1:, 1] * 200, cars[:, 1:, 2] * 12, cars[:, 1:, 3] * 80  # to m and m/s
    out = []
    for lane, side in [(0, 1), (-4, 1), (-4, -1), (4, 1), (4, -1)]:   # lanes are 4 m wide
        there = present & (abs(y - lane) < 2) & ((x > 0) if side == 1 else (x <= 0))
        away = np.where(there, abs(x), np.inf)
        j = away.argmin(1)[:, None]
        distance = np.take_along_axis(away, j, 1)[:, 0]
        seen = np.isfinite(distance)
        closing = np.where(seen, -side * np.take_along_axis(v, j, 1)[:, 0], 0.0)
        gap = np.where(seen, np.maximum(distance - 5, 0), 200.0)  # cars are 5 m long
        ttc = np.full(len(gap), 20.0)
        c = closing > 1e-3
        ttc[c] = np.minimum(gap[c] / closing[c], 20.0)
        out += [gap, closing, ttc]
    return np.column_stack(out + [cars[:, 0, 3] * 80])          # + own speed


def ttc_only(obs):
    return physics(obs)[:, 2]
