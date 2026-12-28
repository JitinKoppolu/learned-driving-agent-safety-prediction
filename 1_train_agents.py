"""Step 1: train the driving agents and give each a driving test.

An agent that almost never or almost always crashes can't be studied, so it is replaced by the
next random seed. This is decided on separate drives, before any crash predictor exists.
Every agent tried is listed in agents.csv. You can stop and restart."""
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

from study import CRASH_RANGE, TEST_DRIVES, TEST_SEED, TRAIN_STEPS, arguments, folder, make_env


def train(job):
    seed, out, steps, drives = job
    import torch
    from stable_baselines3 import DQN
    torch.set_num_threads(1)
    start, path = time.time(), out / f"agent_{seed}.zip"
    if not path.exists():
        model = DQN("MlpPolicy", make_env(), policy_kwargs=dict(net_arch=[256, 256]),
                    learning_rate=5e-4, buffer_size=15_000, learning_starts=200, batch_size=32,
                    gamma=0.8, train_freq=1, gradient_steps=1, target_update_interval=50,
                    exploration_fraction=0.5, seed=seed, device="cpu")
        model.learn(steps)
        model.save(out / f"agent_{seed}_unfinished")
        (out / f"agent_{seed}_unfinished.zip").replace(path)
    model, env, crashes = DQN.load(path, device="cpu"), make_env(), 0
    for i in range(drives):
        obs, _ = env.reset(seed=TEST_SEED + i)
        done = False
        while not done:
            obs, _, ended, timeout, info = env.step(int(model.predict(obs, deterministic=True)[0]))
            done = ended or timeout
        crashes += info["crashed"]
    return seed, crashes / drives, (time.time() - start) / 60


if __name__ == "__main__":
    a = arguments(__doc__)
    out = folder(a.quick)
    steps, drives = (5_000, 40) if a.quick else (TRAIN_STEPS, TEST_DRIVES)
    low, high = (0.0, 0.95) if a.quick else CRASH_RANGE
    table = out / "agents.csv"
    tried = pd.read_csv(table).to_dict("records") if table.exists() else []
    print(f"Training until {a.agents} agents crash in {low:.0%} to {high:.0%} of {drives} test drives")
    with get_context("spawn").Pool(min(a.workers, a.agents)) as pool:
        while (missing := a.agents - sum(t["used"] for t in tried)) > 0:
            if len(tried) >= 4 * a.agents:
                raise SystemExit("Too many unusable agents. Try a larger TRAIN_STEPS in study.py.")
            first = len(tried)
            jobs = [(s, out, steps, drives) for s in range(first, first + missing)]
            for seed, rate, minutes in pool.imap(train, jobs):   # in seed order
                used = bool(low <= rate <= high)
                tried.append(dict(seed=seed, test_crash_rate=rate, used=used))
                pd.DataFrame(tried).to_csv(table, index=False)
                print(f"agent {seed}: crashed in {rate:.0%} of test drives, "
                      f"{'used' if used else 'replaced'} ({minutes:.1f} min)", flush=True)
