"""Step 2: let the trained agents drive and record everything, 5 times per second.
Finished pieces are skipped, so you can stop and restart."""
import time
from multiprocessing import get_context

import numpy as np

from study import (EPISODES, FIRST_SEED, IDLE, QUICK_EPISODES, RECORD_HZ,
                   agents_used, arguments, folder, make_env)

PIECE = 50   # episodes per saved file


def drive(job):
    agent, name, first, count, out = job
    import torch
    from stable_baselines3 import DQN
    torch.set_num_threads(1)
    net = DQN.load(out / f"agent_{agent}", device="cpu").q_net
    env = make_env(name, hz=RECORD_HZ)

    def scores(obs):
        with torch.no_grad():
            return net(torch.as_tensor(np.asarray(obs, dtype=np.float32))).numpy()

    all_obs, lengths, crashed = [], [], []
    for seed in range(first, first + count):
        obs, _ = env.reset(seed=seed)
        seen, done, step = [], False, 0
        while not done:
            seen.append(obs)
            # The agent decides once per second. In between it holds its last decision.
            action = int(scores(obs[None])[0].argmax()) if step % RECORD_HZ == 0 else IDLE
            obs, _, ended, timeout, info = env.step(action)
            step += 1
            done = ended or timeout or step >= 30 * RECORD_HZ
        all_obs.append(np.array(seen, dtype=np.float32))
        lengths.append(len(seen))
        crashed.append(bool(info["crashed"]))
    obs = np.concatenate(all_obs)
    path = out / f"drives_{agent}_{name}_{first}.npz"
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, obs=obs.reshape(len(obs), -1), scores=scores(obs),
                        lengths=lengths, crashed=crashed, seeds=np.arange(first, first + count))
    part.replace(path)
    return agent, name, count, sum(crashed)


if __name__ == "__main__":
    a = arguments(__doc__)
    out, episodes = folder(a.quick), QUICK_EPISODES if a.quick else EPISODES
    agents = agents_used(out)[:a.agents]
    jobs = [(g, n, FIRST_SEED[n] + i, min(PIECE, total - i), out)
            for g in agents for n, total in episodes.items() for i in range(0, total, PIECE)]
    todo = [j for j in jobs if not (out / f"drives_{j[0]}_{j[1]}_{j[2]}.npz").exists()]
    print(f"{len(todo)} of {len(jobs)} pieces to record")
    start = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(drive, todo), 1):
            if i % 10 == 0 or i == len(todo):
                spent = (time.time() - start) / 60
                print(f"{i}/{len(todo)} pieces, {spent:.0f} min so far, "
                      f"about {spent / i * (len(todo) - i):.0f} min left", flush=True)

    print("\nCrash rates:")
    names = [n for n in episodes if n not in ("train", "tune")]
    print("agent  " + "".join(f"{n:>13s}" for n in names))
    for g in agents:
        rates = [np.mean(np.concatenate([np.load(f)["crashed"] for f in sorted(out.glob(f"drives_{g}_{n}_*.npz"))
                                         if ".part" not in f.name])) for n in names]
        print(f"{g:<7d}" + "".join(f"{r:13.1%}" for r in rates))
