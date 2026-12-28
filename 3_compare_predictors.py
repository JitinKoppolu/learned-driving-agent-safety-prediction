"""Step 3: compare crash predictors that differ only in what they see.
Writes results.csv (one row per agent, lead time, predictor and traffic) and prints a summary."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from study import (EPISODES, FALSE_ALARM_TARGET, LEADS, QUICK_EPISODES, RECORD_HZ, TESTS,
                   WINDOW, agents_used, arguments, folder, physics, raw, ttc_only)

INPUTS = {
    "TTC rule": None,
    "physics": lambda d: physics(d["obs"]),
    "raw": lambda d: raw(d["obs"]),
    "raw + scores": lambda d: np.column_stack([raw(d["obs"]), d["scores"]]),
    "physics + scores": lambda d: np.column_stack([physics(d["obs"]), d["scores"]]),
    "scores only": lambda d: d["scores"],
}


def load(out, agent, name, expected):
    files = [f for f in sorted(out.glob(f"drives_{agent}_{name}_*.npz")) if ".part" not in f.name]
    parts = [dict(np.load(f)) for f in files]
    found = sum(len(p["lengths"]) for p in parts)
    if found != expected:
        raise SystemExit(f"agent {agent}, {name}: {found} of {expected} episodes. Run 2_record_drives.py first.")
    n = np.concatenate([p["lengths"] for p in parts])
    return dict(obs=np.concatenate([p["obs"] for p in parts]),
                scores=np.concatenate([p["scores"] for p in parts]),
                left=np.concatenate([np.arange(k, 0, -1) for k in n]) / RECORD_HZ,  # seconds to the end
                time=np.concatenate([np.arange(k) for k in n]),
                crash=np.repeat(np.concatenate([p["crashed"] for p in parts]), n),
                episode=np.repeat(np.arange(len(n)), n))


def moments(d, lead):
    """early = LEAD to LEAD+WINDOW s before a crash. safe = episodes with no crash, minus their
    last seconds, because we never see what would have happened next."""
    early = d["crash"] & (d["left"] >= lead) & (d["left"] < lead + WINDOW)
    safe = ~d["crash"] & (d["left"] >= lead + WINDOW)
    return early, safe


def fit(x, d, lead, seed):
    """Learns 'will it crash within LEAD+WINDOW seconds?' from one moment per second."""
    use = (d["time"] % RECORD_HZ == 0) & (d["crash"] | (d["left"] >= lead + WINDOW))
    target = d["crash"] & (d["left"] < lead + WINDOW)
    model = RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=seed)
    return model.fit(x[use], target[use])


def caught(alarm, d, early):
    """Share of crashes with at least one alarm in the early window."""
    return pd.Series(alarm[early]).groupby(d["episode"][early]).any().mean()


def by_chance(alarm, d, safe):
    """How often a WINDOW-long stretch of safe driving holds an alarm: what 'caught' means for luck."""
    block = d["episode"][safe] * 1000 + d["time"][safe] // (RECORD_HZ * WINDOW)
    return pd.Series(alarm[safe]).groupby(block).any().mean()


def evaluate(out, agent, episodes):
    sets = {n: load(out, agent, n, episodes[n]) for n in ["train", "tune", *TESTS]}
    for name, see in INPUTS.items():
        x = {n: -ttc_only(d["obs"]) if see is None else see(d) for n, d in sets.items()}
        for lead in LEADS:
            if see is None:
                risk = x
            else:
                model = fit(x["train"], sets["train"], lead, agent)
                risk = {n: model.predict_proba(x[n])[:, 1] for n in ["tune", *TESTS]}
            _, safe = moments(sets["tune"], lead)
            if not safe.any():
                print(f"agent {agent}: no crash-free tuning drives, skipped")
                return
            limit = np.quantile(risk["tune"][safe], 1 - FALSE_ALARM_TARGET)
            for n in TESTS:
                d, r = sets[n], risk[n]
                early, safe = moments(d, lead)
                crashes = len(np.unique(d["episode"][early]))
                if not crashes or not safe.any():
                    continue
                reset = np.quantile(r[safe], 1 - FALSE_ALARM_TARGET)
                yield dict(agent=agent, lead=lead, predictor=name, traffic=n, crashes=crashes,
                           safe_episodes=len(np.unique(d["episode"][safe])),
                           false_alarms=(r[safe] > limit).mean(),
                           caught=caught(r > limit, d, early),
                           caught_after_reset=caught(r > reset, d, early),
                           by_chance_after_reset=by_chance(r > reset, d, safe),
                           ranking_auc=roc_auc_score(np.r_[np.ones(early.sum()), np.zeros(safe.sum())],
                                                     np.r_[r[early], r[safe]]))


if __name__ == "__main__":
    a = arguments(__doc__)
    out, episodes = folder(a.quick), QUICK_EPISODES if a.quick else EPISODES
    rows = []
    for agent in agents_used(out)[:a.agents]:
        rows += evaluate(out, agent, episodes)
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        print(f"agent {agent} done", flush=True)
    r = pd.DataFrame(rows)

    names = {"ranking_auc": "Ranking (1.0 perfect, 0.5 guessing)",
             "false_alarms": "False alarms, alarm tuned in normal traffic (goal 5%)",
             "caught_after_reset": "Crashes caught, alarm re-tuned to 5% false alarms"}
    for lead in LEADS:
        print(f"\n================ warning {lead} seconds ahead, average over agents ================")
        for column, title in names.items():
            t = r[r.lead == lead].pivot_table(index="predictor", columns="traffic", values=column)
            print(f"\n{title}\n{t.reindex(index=list(INPUTS), columns=TESTS).round(3).to_string()}")

    w = r.pivot_table(index=["lead", "traffic", "agent"], columns="predictor", values="ranking_auc")
    gap = (w["physics"] - w["raw"]).unstack("agent")
    print("\n================ main question ================")
    print("Ranking of 'physics' minus 'raw', for each agent. Above 0 favors physics.")
    print("Main result = 2 seconds ahead, dense_1.25. Empty = that agent had no crash-free drives.")
    print(gap.reindex([(l, t) for l in LEADS for t in TESTS]).round(3).to_string())
    main = gap.loc[(LEADS[0], "dense_1.25")].dropna()
    if len(main) > 1:
        half = stats.t.ppf(.975, len(main) - 1) * main.std(ddof=1) / len(main) ** .5
        print(f"\nMain result: {main.mean():+.3f}, 95% interval {main.mean() - half:+.3f} to "
              f"{main.mean() + half:+.3f}, {len(main)} agents")
    if a.quick:
        print("\nQUICK RUN: this only shows that the scripts work. Do not report these numbers.")
