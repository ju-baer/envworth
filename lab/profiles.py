"""pilot vs full. Each profile has its own Modal app, Volume, results folder, runs file and pack file (no leakage)."""
import os
_M05, _M15 = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"

PROFILES = {
    # ~$4-6: 6 train envs x 2 seeds, 2 holdouts. Goal: pipeline runs, atlas is reliable (H1 gate), proxies have signal.
    "pilot": dict(
        name="pilot", gpu="A10G", cap=12.0, main="m05", models={"m05": (_M05, 8)},
        train_envs=["arith", "track", "caesar", "logic", "gridwalk", "counting"], holdout_envs=["bitops", "setops"],
        warm_steps=25, steps=70, seeds=[0, 1], eval_items=140, n_null=1, sweep=dict(n_items=8, n=2, dmax=8),
        mix_m=3, mix_steps=120, arms=dict(random=2, category=1, proxy_fl=1, proxy_sum=1, atlas_fl=1, uniform_all=1), arm_seeds=[0],
        port_envs=[], gsm8k_n=100, max_parallel=6),
    # ~$45-60 if the smoke test confirms speeds; leaves headroom for a 3rd seed.
    "full": dict(
        name="full", gpu="A10G", cap=85.0, main="m05", models={"m05": (_M05, 8), "m15": (_M15, 4)},
        train_envs="all", holdout_envs="all",
        warm_steps=30, steps=100, seeds=[0, 1], eval_items=180, n_null=2, sweep=dict(n_items=16, n=4, dmax=9),
        mix_m=5, mix_steps=120, arms=dict(random=3, category=2, proxy_fl=1, proxy_sum=1, atlas_fl=1, uniform_all=1), arm_seeds=[0, 1],
        port_envs=["arith", "modchain", "track", "perm", "listops", "seqnext", "counting", "logic", "gridwalk", "clock"],
        port_arms=dict(random=2, proxy_fl=1, atlas_fl=1), gsm8k_n=500, max_parallel=8),
}


def get(name=None):
    name = name or os.environ.get("ENVWORTH_PROFILE")
    if not name and os.path.exists("profile.txt"):
        name = open("profile.txt").read().strip()
    return PROFILES[name or "pilot"]


def app_name(p): return f"envworth-{p['name']}"
def vol_name(p): return f"envworth-{p['name']}-vol"


def n_runs(p):
    from lab import envs
    tr = envs.TRAIN_ENVS if p["train_envs"] == "all" else p["train_envs"]
    atlas = len(tr) * len(p["seeds"]) + p["n_null"]
    mix = sum(p["arms"].values()) * len(p["arm_seeds"])
    port = len(p.get("port_envs", [])) + sum(p.get("port_arms", {}).values())
    return dict(atlas=atlas, mix=mix, port15=port)


def plan_cost(p, sps):
    """sps: measured seconds/step per model tag. Training + ~35% for evals/proxies/warm-up/GSM8K."""
    from lab import cost
    n = n_runs(p); g = p["gpu"]
    c = {"atlas (main)": cost.project(sps[p["main"]], p["steps"], n["atlas"], g),
         "mixtures (main)": cost.project(sps[p["main"]], p["mix_steps"], n["mix"], g)}
    if "m15" in sps and n["port15"]:
        pa = len(p["port_envs"]); pm = sum(p["port_arms"].values())
        c["portability (1.5B)"] = cost.project(sps["m15"], p["steps"], pa, g) + cost.project(sps["m15"], p["mix_steps"], pm, g)
    tot = sum(c.values()) * 1.35
    return c, tot
