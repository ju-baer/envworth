import json, textwrap
def md(t): return {"cell_type":"markdown","metadata":{},"source":textwrap.dedent(t).strip("\n").splitlines(True)}
def code(t): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":textwrap.dedent(t).strip("\n").splitlines(True)}
def save(name, cells):
    json.dump({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}, open(f"notebooks/{name}.ipynb","w"), indent=1)

HEAD = code('''
import sys, json, os, time, random; sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from lab import profiles, local, envs, cost, analysis as A
P = profiles.get(); MAIN = P["main"]; HF = {t: v[0] for t, v in P["models"].items()}
TRAIN = envs.TRAIN_ENVS if P["train_envs"] == "all" else P["train_envs"]
HOLD = envs.HOLDOUT_ENVS if P["holdout_envs"] == "all" else P["holdout_envs"]
THETA0 = lambda tag: f"/vol/theta0/{tag}"
PACK = f"pack_{P['name']}.json"
def load_pack(tag=MAIN): return json.load(open(PACK))[tag]
def load_res(name, step):
    fs = local.find(f"res_{name}_{step}.json"); return json.load(open(fs[0])) if fs else None
print("PROFILE:", P["name"], "| GPU", P["gpu"], "| cap $", P["cap"], "| main:", HF[MAIN], "| train envs:", len(TRAIN), "| holdouts:", len(HOLD))
''')

# ---------------------------------------------------------------- 00
save("00_setup_budget", [
md('''
# ENVWORTH — *What is an RL environment worth?*
**Pricing open RL environments without training them.** Given a pool of procedural, verifiable environments, can cheap measurements on the *untrained* model (minutes, cents)
predict which environments will help — and help *which other skills* — before any RL compute is spent? We build (1) an open 26-environment pack, (2) a measured **transfer atlas**
(train on env *i*, test on env *j*), (3) training-free **price tags** (learnability + gradient alignment), and (4) a compute-matched test of whether price-guided selection beats random.

Hypotheses and decision rules are fixed in `PREREG.md` **before** the main runs.

**Profiles.** `pilot` (~$4–6, 6 envs) checks the pipeline and the reliability gate. `full` (~$45–60 projected) is the real study, with headroom for a 3rd seed. Separate Modal app/Volume/results per profile.
'''),
code('''
PROFILE = "pilot"            # "pilot" or "full" -> re-run this notebook after changing
open("profile.txt", "w").write(PROFILE)
%pip install -q modal numpy pandas matplotlib
'''),
md('One-time auth in a terminal: `modal setup`. If your plan offers a workspace spend limit, set it too; the ledger guard is a soft limit.'),
code('''
import sys; sys.path.insert(0, "..")
import modal; print("modal", modal.__version__)
'''),
code('!cd .. && ENVWORTH_PROFILE={PROFILE} modal deploy modal_app.py'),
HEAD,
code('local.fn("warmup").remote([HF[t] for t in P["models"]])'),
md('### Smoke test: 3 GRPO steps per model → s/step → projected cost of the whole plan'),
code('''
sps = {}
for tag, (hf, mb) in P["models"].items():
    if tag != MAIN and P["name"] == "pilot": continue
    spec = {e: [2, 4] for e in TRAIN[:3]}
    recs = local.fn("smoke").remote(dict(tag=tag, base=hf, spec=spec, micro_bs=mb))
    sps[tag] = sum(r["sec"] for r in recs[1:]) / max(1, len(recs) - 1)
    print(tag, "s/step ≈", round(sps[tag], 1), "| generation share ≈", round(sum(r["t_gen"] for r in recs) / sum(r["sec"] for r in recs), 2))
json.dump(sps, open(f"sec_per_step_{P['name']}.json", "w"))
'''),
code('''
parts, tot = profiles.plan_cost(P, sps); print({k: round(v, 1) for k, v in parts.items()}); print("runs:", profiles.n_runs(P))
print(f"PLAN TOTAL ≈ ${tot:.1f} (training + ~35% evals/proxies/warm-up/GSM8K) vs cap ${P['cap']:.0f}")
if tot > P["cap"]: print("!! plan exceeds the cap -> cut seeds/steps/arms in lab/profiles.py")
df, spent = local.ledger(); print(f"SPENT SO FAR ${spent:.2f}")
'''),
md('**Gate:** proceed only if the smoke test ran and the projected plan fits under the cap. (The cost model is only as good as the measured s/step.)'),
])

# ---------------------------------------------------------------- 01
save("01_environment_pack", [
md('''
# 01 · The open environment pack, shared start point θ0, difficulty bands
**Open data method.** 26 procedural environments (20 train + 6 holdout, 7 human categories) — each a pure function of (namespace, env, difficulty, index): unlimited data, disjoint splits by construction, exact verifiers, a difficulty knob.
Adding an environment = one function. Two design choices make transfer measurable:
* **θ0 = format-warmed model.** A short RL stage whose reward is *only* “well-formed `<answer>` tag” (no correctness signal) so that every arm starts with the format already learned. Otherwise every run shows a shared “learned the format” gain that masquerades as transfer.
* **Difficulty bands.** Each env is sampled where θ0's chance-corrected pass-rate is 0.15–0.85, so there is learning signal and headroom on both sides.
'''),
HEAD,
code('''
rows = []
for e in envs.ENVS:
    its = [envs.make_item(e, 4, i, "chk") for i in range(300)]
    top = pd.Series([i.answer for i in its]).value_counts(normalize=True).iloc[0]
    assert all(envs.is_correct(i, f"<answer>{i.answer}</answer>") for i in its)
    rows.append(dict(env=e, category=envs.CATEGORY[e], split=envs.ENVS[e][2], top_answer_share=round(top, 2)))
print(pd.DataFrame(rows).to_string(index=False)); print("\\nexample:\\n", envs.make_item("shortest", 4, 0, "demo").question)
'''),
md('### θ0: format-only warm-up (no correctness reward). Shared by every run.'),
code('''
hf, mb = P["models"][MAIN]
warm = local.fn("format_warmup").remote(dict(tag=MAIN, hf=hf, spec={e: [1, 3] for e in TRAIN + HOLD}, steps=P["warm_steps"], micro_bs=mb, lr=1e-4))
print(warm)
'''),
md('**Check:** `last` (format rate) should be ≥ 0.9. If not, raise `warm_steps` and rerun this cell — all downstream numbers assume θ0 has the format.'),
code('''
sw = P["sweep"]
calib = local.fn("calibrate").remote(dict(tag=MAIN, base=THETA0(MAIN), envs=TRAIN + HOLD, n_items=sw["n_items"], n=sw["n"], dmax=sw["dmax"]))
bands, usable, pbar = A.bands_from_calib(calib)
card = pd.DataFrame([dict(env=e, category=envs.CATEGORY[e], split=envs.ENVS[e][2], band=bands[e], p_theta0=round(pbar[e], 2), chance=A.CHANCE.get(e, 0.0), usable=usable[e]) for e in TRAIN + HOLD])
print(card.to_string(index=False))
pack = json.load(open(PACK)) if os.path.exists(PACK) else {}
pack[MAIN] = dict(bands=bands, usable=usable, p=pbar, train_use=[e for e in TRAIN if usable[e]], hold_use=[e for e in HOLD if usable[e]])
json.dump(pack, open(PACK, "w"), indent=1); print("train usable:", len(pack[MAIN]["train_use"]), "/", len(TRAIN), "| holdout usable:", len(pack[MAIN]["hold_use"]), "/", len(HOLD))
'''),
md('''
**Gate (data):** ≥ ~70% of train envs and ≥ ~50% of holdouts usable. Unusable envs (too hard / too easy at every difficulty for θ0) are dropped and reported — that *is* a pack-quality finding.
'''),
])

# ---------------------------------------------------------------- 02
save("02_transfer_atlas", [
md('''
# 02 · The transfer atlas
For each training env *i* (2 seeds): GRPO on *only* env *i* for a fixed number of steps from θ0. Then evaluate **greedily** on every env *j* (train + holdout) with the same items for every model (paired).
`T[i,j] = acc_j(θ_i) − acc_j(θ0)`. Plus **null runs** (random reward) to measure generic drift.

**H1 (reliability gate):** test–retest Spearman of column-centred off-diagonal T between the two seeds ≥ 0.3. If it fails, the atlas is noise: raise steps/eval items before any downstream spend.
**H2 (structure):** T has low effective rank, and human categories explain only part of it.
'''),
HEAD,
code('''
pk = load_pack(); TU, HU = pk["train_use"], pk["hold_use"]; B = pk["bands"]; TARGETS = TU + HU
hf, mb = P["models"][MAIN]
def atlas_cfg(env, seed): return dict(name=f"{MAIN}_a_{env}_s{seed}", base=THETA0(MAIN), steps=P["steps"], spec={env: B[env]}, seed=seed, micro_bs=mb)
def null_cfg(k): return dict(name=f"{MAIN}_null{k}", base=THETA0(MAIN), steps=P["steps"], spec={e: B[e] for e in TU[:5]}, seed=100 + k, micro_bs=mb, reward_mode="random")
jobs = [(c["name"], c) for c in [atlas_cfg(e, s) for s in P["seeds"] for e in TU] + [null_cfg(k) for k in range(P["n_null"])]]
print(len(jobs), "training runs"); print(local.queue("train_run", jobs, max_parallel=P["max_parallel"]))
'''),
code('''
local.pull("/logs")
rows = []
for e in TU:
    for s in P["seeds"]:
        d = pd.read_json(local.find(f"{MAIN}_a_{e}_s{s}.jsonl", must="logs")[0], lines=True); k = max(5, len(d) // 5)
        rows.append(dict(env=e, seed=s, reward_start=d.reward.head(k).mean(), reward_end=d.reward.tail(k).mean(), len_end=d.len.tail(k).mean()))
L = pd.DataFrame(rows).groupby("env").mean(numeric_only=True).assign(gain=lambda x: x.reward_end - x.reward_start); print(L.round(3))
'''),
md('### Evaluate every model on every env (greedy, paired items)'),
code('''
names = [f"{MAIN}_a_{e}_s{s}" for s in P["seeds"] for e in TU] + [f"{MAIN}_null{k}" for k in range(P["n_null"])]
models = [dict(name=f"theta0_{MAIN}", ckpt=None)] + [dict(name=n, ckpt=P["steps"]) for n in names]
chunks = [models[i:i + 6] for i in range(0, len(models), 6)]
jobs = [(f"ev_{MAIN}_{i}", dict(tag=f"ev{i}", base=THETA0(MAIN), bands=B, env_list=TARGETS, n_items=P["eval_items"], gsm8k_n=0, models=m)) for i, m in enumerate(chunks)]
print(local.queue("eval_models", jobs, max_parallel=P["max_parallel"])); local.pull("/eval")
'''),
code('''
acc0 = {j: load_res(f"theta0_{MAIN}", 0)["envs"][j]["acc"] for j in TARGETS}
def acc_of(name): r = load_res(name, P["steps"])["envs"]; return {j: r[j]["acc"] for j in TARGETS}
Ts = {s: A.transfer_matrix({e: acc_of(f"{MAIN}_a_{e}_s{s}") for e in TU}, acc0, TU, TARGETS) for s in P["seeds"]}
Tnull = np.array([[acc_of(f"{MAIN}_null{k}")[j] - acc0[j] for j in TARGETS] for k in range(P["n_null"])])
T = np.mean([Ts[s] for s in P["seeds"]], 0); mask = A.offdiag_mask(TU, TARGETS)
np.savez(f"atlas_{P['name']}.npz", T=T, **{f"T_s{s}": Ts[s] for s in P["seeds"]}, Tnull=Tnull, train=TU, targets=TARGETS)
print("θ0 accuracy by env:", {j: round(v, 2) for j, v in acc0.items()})
print("diagonal (in-env) gain, mean:", round(np.mean([T[i, i] for i in range(len(TU))]), 3), "| off-diagonal mean:", round(T[mask].mean(), 3), "| null |T| mean:", round(np.abs(Tnull).mean(), 3))
'''),
md('### H1 — reliability gate'),
code('''
s0, s1 = P["seeds"][:2]
pooled, per_target = A.reliability(Ts[s0], Ts[s1], mask, centered=True)
pooled_raw, _ = A.reliability(Ts[s0], Ts[s1], mask, centered=False)
sd_T, sd_null = T[mask].std(), Tnull.std()
print(f"test-retest Spearman (column-centred): pooled {pooled:.2f} | mean per-target {per_target:.2f} | uncentred pooled {pooled_raw:.2f}")
print(f"SD of off-diagonal T {sd_T:.3f} vs SD of null-run T {sd_null:.3f}  (signal/null = {sd_T / max(sd_null, 1e-9):.1f}x)")
GATE_H1 = bool(pooled >= 0.3); print("GATE H1 (pooled >= 0.3):", GATE_H1)
'''),
md('**If H1 fails:** the atlas cannot support downstream claims. Raise `steps` and/or `eval_items` in `lab/profiles.py` (cheapest first: `eval_items`), rerun this notebook. Do not proceed to pricing.'),
md('### H2 — structure'),
code('''
Tc = A.column_center(T); I = len(TU)
print("participation ratio of centred atlas (effective # of skill axes):", round(A.participation_ratio(Tc), 2), "of max", min(Tc.shape))
cat = np.array([[envs.CATEGORY[i] == envs.CATEGORY[j] for j in TARGETS] for i in TU]); m2 = mask & True
same, diff = Tc[m2 & cat], Tc[m2 & ~cat]
print(f"centred transfer: same-category {same.mean():+.3f} (n={same.size}) vs different-category {diff.mean():+.3f} (n={diff.size}); Spearman(same_cat, T) = {A.spearman(cat[m2].astype(float), Tc[m2]):.2f}")
fig, ax = plt.subplots(1, 2, figsize=(14, 5)); v = np.abs(T).max()
ax[0].imshow(T, cmap="RdBu", vmin=-v, vmax=v, aspect="auto"); ax[0].set_title("T[i,j] = Δacc on j after training on i"); 
ax[1].imshow(Tc, cmap="RdBu", vmin=-v, vmax=v, aspect="auto"); ax[1].set_title("column-centred (env-specific transfer)")
for a in ax: a.set_yticks(range(I)); a.set_yticklabels(TU, fontsize=7); a.set_xticks(range(len(TARGETS))); a.set_xticklabels(TARGETS, rotation=90, fontsize=7)
plt.tight_layout(); plt.show()
'''),
])

# ---------------------------------------------------------------- 03
save("03_pricing", [
md('''
# 03 · Pricing environments without training them
**Price tags from θ0 only** (one rollout batch per env + a few forward/backward passes ≈ cents):
* **learnability** `mixed_i` — fraction of GRPO groups with mixed outcomes (only those carry gradient), with `p_hat`, length;
* **alignment** `cos(g_i, g_j)` — cosine of per-env GRPO gradients w.r.t. a fixed LoRA parametrisation (first-order transfer: a step along g_i changes loss_j by ∝ g_i·g_j); raw and sign versions;
* **baselines:** same human category; cosine of mean prompt representations; learnability alone.

**H3 (pre-registered):** mean per-target Spearman between a price tag and measured T (ranking training envs for each target) is > 0 with a 95% CI excluding 0, and `mixed × cos` beats the category and representation baselines.
'''),
HEAD,
code('''
pk = load_pack(); TU, HU = pk["train_use"], pk["hold_use"]; B = pk["bands"]; TARGETS = TU + HU
z = np.load(f"atlas_{P['name']}.npz", allow_pickle=True); T = z["T"]; I, J = T.shape; mask = A.offdiag_mask(TU, TARGETS)
print(local.fn("proxies").remote(dict(tag=MAIN, base=THETA0(MAIN), bands=B, env_list=TARGETS, n_batches=2))); local.pull("/eval")
px = json.load(open(local.find(f"proxies_{MAIN}.json")[0])); assert px["envs"] == TARGETS
st = pd.DataFrame(px["stats"]).T; st["category"] = [envs.CATEGORY[e] for e in st.index]; print(st.round(3))
'''),
code('''
mixed = np.array([px["stats"][e]["mixed"] for e in TU]); p_hat = np.array([px["stats"][e]["p"] for e in TU])
cr, cs, hc = (np.array(px[k])[:I, :] for k in ("cos_raw", "cos_sign", "hid_cos"))
cat = np.array([[envs.CATEGORY[i] == envs.CATEGORY[j] for j in TARGETS] for i in TU]).astype(float)
rng = np.random.default_rng(0)
preds = {"learnability only (mixed_i)": np.repeat(mixed[:, None], J, 1), "cos_raw": cr, "mixed x cos_raw": mixed[:, None] * cr,
         "mixed x cos_sign": mixed[:, None] * cs, "representation cosine": hc, "same human category": cat, "random": rng.normal(size=(I, J))}
rows, per = [], {}
for k, v in preds.items():
    r = A.per_target_spearman(v, T, mask); per[k] = r; m, lo, hi = A.boot_mean(r)
    rows.append(dict(predictor=k, mean_per_target_spearman=m, ci_lo=lo, ci_hi=hi, pooled_centred_spearman=A.spearman(v[mask], A.column_center(T)[mask])))
R = pd.DataFrame(rows).round(3); print(R.to_string(index=False))
'''),
code('''
def pdiff(a, b): n = min(len(per[a]), len(per[b])); return A.paired_boot_diff(per[a][:n], per[b][:n])
for a, b in [("mixed x cos_raw", "same human category"), ("mixed x cos_raw", "representation cosine"), ("mixed x cos_raw", "learnability only (mixed_i)")]:
    m, lo, hi = pdiff(a, b); print(f"{a}  minus  {b}:  {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
diag = np.array([T[i, i] for i in range(I)])
print("learnability -> realised in-env gain: Spearman(mixed_i, T_ii) =", round(A.spearman(mixed, diag), 2), "| Spearman(p(1-p), T_ii) =", round(A.spearman(p_hat * (1 - p_hat), diag), 2))
rel = np.array([px["stats"][e]["rel"] for e in TU]); print("gradient split-half reliability (ceiling for alignment): median", round(float(np.median(rel)), 2))
'''),
md('### Leave-one-environment-out: does a fitted combination generalise to unseen environments?'),
code('''
feats = [mixed[:, None] * cr, hc, cat, np.repeat(mixed[:, None], J, 1)]
pred = A.loeo_predict(feats, T, mask)
print("LOEO pooled Spearman (fitted combo, entries of the held-out env predicted from the other envs):", round(A.spearman(pred[mask], T[mask]), 3))
for nm, f in [("mixed x cos_raw only", [feats[0]]), ("category only", [feats[2]]), ("representation only", [feats[1]])]:
    pr = A.loeo_predict(f, T, mask); print(f"  {nm}: {A.spearman(pr[mask], T[mask]):.3f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); ax[0].scatter((mixed[:, None] * cr)[mask], T[mask], s=6, alpha=.5); ax[0].set_xlabel("mixed_i x cos_raw(i,j)"); ax[0].set_ylabel("measured T[i,j]")
ax[1].barh(R.predictor, R.mean_per_target_spearman, xerr=[R.mean_per_target_spearman - R.ci_lo, R.ci_hi - R.mean_per_target_spearman]); ax[1].set_xlabel("mean per-target Spearman"); plt.tight_layout(); plt.show()
'''),
md('''
**Reading it.** Positive and above baselines → the price tag works and §04 tests whether it *pays off*. Near zero → report as a negative result: first-order gradient alignment at θ0 does not predict multi-step RL transfer here;
inspect where it fails (the scatter) before concluding.
'''),
])

# ---------------------------------------------------------------- 04
save("04_selection_portability_release", [
md('''
# 04 · Does pricing pay off? Portability to a bigger model. Release.
**H4:** with total RL steps fixed, an m-environment mixture chosen by **training-free price tags** beats random mixtures on *held-out* environments (never trained on), capturing a meaningful share of the oracle gap (oracle = atlas-greedy, which needed all the atlas runs). External check: GSM8K (greedy).
**H5:** the 0.5B atlas/price tags carry over to Qwen2.5-1.5B (cheap model prices environments for the expensive one).

Arms (all compute-matched): `random` (several draws) · `category` (one env from each of m distinct categories) · `proxy_fl` (facility-location on mixed×cos, targets = holdouts) · `proxy_sum` (additive form) · `atlas_fl` (oracle) · `uniform_all`.
'''),
HEAD,
code('''
pk = load_pack(); TU, HU = pk["train_use"], pk["hold_use"]; B = pk["bands"]; TARGETS = TU + HU; I = len(TU)
z = np.load(f"atlas_{P['name']}.npz", allow_pickle=True); T = z["T"]; px = json.load(open(local.find(f"proxies_{MAIN}.json")[0]))
mixed = np.array([px["stats"][e]["mixed"] for e in TU]); mask = A.offdiag_mask(TU, TARGETS)
cr, cs = np.array(px["cos_raw"])[:I, :], np.array(px["cos_sign"])[:I, :]
sub = lambda M: M[:, I:]                                   # columns = holdout targets
rr = np.nanmean(A.per_target_spearman(mixed[:, None] * cr, T, mask)); rs = np.nanmean(A.per_target_spearman(mixed[:, None] * cs, T, mask))
ALIGN = cr if rr >= rs else cs; print(f"alignment form chosen from the ATLAS only (not from mixture results): {'raw' if rr >= rs else 'sign'}  (per-target rho {rr:.2f} vs {rs:.2f})")
S_px = mixed[:, None] * np.clip(ALIGN, 0, None); S_or = np.clip(T, 0, None); m = P["mix_m"]
rng = random.Random(0); cats = sorted({envs.CATEGORY[e] for e in TU})
subsets = {}
for k in range(P["arms"]["random"]): subsets[f"random{k}"] = rng.sample(range(I), m)
for k in range(P["arms"]["category"]):
    cs_ = rng.sample(cats, min(m, len(cats))); subsets[f"category{k}"] = [rng.choice([i for i in range(I) if envs.CATEGORY[TU[i]] == c]) for c in cs_]
subsets["proxy_fl0"] = A.greedy_select(sub(S_px), m, "fl"); subsets["proxy_sum0"] = A.greedy_select(sub(S_px), m, "sum")
subsets["atlas_fl0"] = A.greedy_select(sub(S_or), m, "fl"); subsets["uniform_all0"] = list(range(I))
for k, v in subsets.items(): print(f"{k:14s}", [TU[i] for i in v] if len(v) <= 8 else f"all {len(v)} envs")
json.dump({k: [TU[i] for i in v] for k, v in subsets.items()}, open(f"subsets_{P['name']}.json", "w"), indent=1)
'''),
code('''
hf, mb = P["models"][MAIN]
def mix_name(arm, s): return f"{MAIN}_mix_{arm}_s{s}"
jobs = [(mix_name(a, s), dict(name=mix_name(a, s), base=THETA0(MAIN), steps=P["mix_steps"], spec={TU[i]: B[TU[i]] for i in v}, seed=200 + s, micro_bs=mb))
        for a, v in subsets.items() for s in P["arm_seeds"]]
print(len(jobs), "mixture runs"); print(local.queue("train_run", jobs, max_parallel=P["max_parallel"]))
'''),
code('''
models = [dict(name=f"theta0g_{MAIN}", ckpt=None)] + [dict(name=mix_name(a, s), ckpt=P["mix_steps"]) for a in subsets for s in P["arm_seeds"]]
jobs = [(f"evm_{MAIN}_{i}", dict(tag=f"evm{i}", base=THETA0(MAIN), bands=B, env_list=HU, n_items=P["eval_items"], gsm8k_n=P["gsm8k_n"], models=models[i:i + 5])) for i in range(0, len(models), 5)]
print(local.queue("eval_models", jobs, max_parallel=P["max_parallel"])); local.pull("/eval")
'''),
code('''
r0 = load_res(f"theta0g_{MAIN}", 0); g0 = r0["gsm8k"]["acc"]; a0 = np.mean([r0["envs"][j]["acc"] for j in HU])
rows = []
for a in subsets:
    for s in P["arm_seeds"]:
        r = load_res(mix_name(a, s), P["mix_steps"])
        rows.append(dict(arm=a.rstrip("0123456789"), run=a, seed=s, holdout_gain=np.mean([r["envs"][j]["acc"] for j in HU]) - a0, gsm8k_gain=r["gsm8k"]["acc"] - g0))
D = pd.DataFrame(rows); S = D.groupby("arm").agg(n=("run", "count"), holdout_gain=("holdout_gain", "mean"), gsm8k_gain=("gsm8k_gain", "mean")).round(4); print(S)
def ci(x): return A.boot_mean(np.asarray(x))
def diff(arm_a, arm_b, col, B_=4000):
    a, b = D[D.arm == arm_a][col].values, D[D.arm == arm_b][col].values; g = np.random.default_rng(0)
    d = [g.choice(a, len(a)).mean() - g.choice(b, len(b)).mean() for _ in range(B_)]; return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
for a, b in [("proxy_fl", "random"), ("proxy_sum", "random"), ("atlas_fl", "random"), ("category", "random"), ("proxy_fl", "category"), ("uniform_all", "random")]:
    if (D.arm == a).any() and (D.arm == b).any(): print(f"holdout gain  {a} - {b}: {diff(a, b, 'holdout_gain')[0]:+.4f}  95% CI [{diff(a, b, 'holdout_gain')[1]:+.4f}, {diff(a, b, 'holdout_gain')[2]:+.4f}]   | GSM8K: {diff(a, b, 'gsm8k_gain')[0]:+.4f}")
if {"proxy_fl", "random", "atlas_fl"} <= set(D.arm): print("fraction of oracle-vs-random gap captured by proxy_fl:", round((S.loc["proxy_fl", "holdout_gain"] - S.loc["random", "holdout_gain"]) / (S.loc["atlas_fl", "holdout_gain"] - S.loc["random", "holdout_gain"] + 1e-9), 2))
'''),
md('''
### Portability to Qwen2.5-1.5B (full profile)
θ0 + bands for 1.5B, an atlas on `port_envs` (1 seed), then 1.5B mixtures using the subsets **selected from the 0.5B atlas/price tags**.
'''),
code('''
if P["port_envs"]:
    hf15, mb15 = P["models"]["m15"]
    print(local.fn("format_warmup").remote(dict(tag="m15", hf=hf15, spec={e: [1, 3] for e in TU + HU}, steps=P["warm_steps"], micro_bs=mb15, lr=1e-4)))
    sw = P["sweep"]; cal = local.fn("calibrate").remote(dict(tag="m15", base=THETA0("m15"), envs=TU + HU, n_items=sw["n_items"], n=sw["n"], dmax=sw["dmax"]))
    b15, u15, p15 = A.bands_from_calib(cal); pk_all = json.load(open(PACK)); pk_all["m15"] = dict(bands=b15, usable=u15, p=p15); json.dump(pk_all, open(PACK, "w"), indent=1)
    print("1.5B usable envs:", sum(u15.values()), "/", len(u15))
'''),
code('''
if P["port_envs"]:
    PE = [e for e in P["port_envs"] if e in TU and u15[e]]
    jobs = [(f"m15_a_{e}_s0", dict(name=f"m15_a_{e}_s0", base=THETA0("m15"), steps=P["steps"], spec={e: b15[e]}, seed=0, micro_bs=mb15)) for e in PE]
    pk_sub = json.load(open(f"subsets_{P['name']}.json")); arms15 = {}
    for arm, n in P["port_arms"].items():
        for k in range(n): arms15[f"{arm}{k}"] = pk_sub[f"{arm}{k}"] if f"{arm}{k}" in pk_sub else pk_sub[f"{arm}0"]
    jobs += [(f"m15_mix_{a}_s0", dict(name=f"m15_mix_{a}_s0", base=THETA0("m15"), steps=P["mix_steps"], spec={e: b15[e] for e in v if u15[e]}, seed=200, micro_bs=mb15)) for a, v in arms15.items()]
    print(local.queue("train_run", jobs, max_parallel=P["max_parallel"]))
    HU15 = [e for e in HU if u15[e]]; tg = PE + HU15
    ms = [dict(name="theta0g_m15", ckpt=None)] + [dict(name=f"m15_a_{e}_s0", ckpt=P["steps"]) for e in PE] + [dict(name=f"m15_mix_{a}_s0", ckpt=P["mix_steps"]) for a in arms15]
    ej = [(f"ev15_{i}", dict(tag=f"ev15_{i}", base=THETA0("m15"), bands=b15, env_list=tg, n_items=P["eval_items"], gsm8k_n=P["gsm8k_n"], models=ms[i:i + 4])) for i in range(0, len(ms), 4)]
    print(local.queue("eval_models", ej, max_parallel=P["max_parallel"])); local.pull("/eval")
'''),
code('''
if P["port_envs"]:
    a15 = {j: load_res("theta0g_m15", 0)["envs"][j]["acc"] for j in tg}
    T15 = np.array([[load_res(f"m15_a_{e}_s0", P["steps"])["envs"][j]["acc"] - a15[j] for j in tg] for e in PE])
    rows_i = [TU.index(e) for e in PE]; cols = [TARGETS.index(j) for j in tg]; T05 = T[np.ix_(rows_i, cols)]
    m15mask = np.array([[e != j for j in tg] for e in PE])
    rho_t = [A.spearman(T05[m15mask[:, c], c], T15[m15mask[:, c], c]) for c in range(len(tg)) if m15mask[:, c].sum() >= 4]
    print("PORTABILITY 0.5B -> 1.5B: mean per-target Spearman of teacher rankings:", np.round(A.boot_mean(rho_t), 3), "| value vector (mean transfer) Spearman:", round(A.spearman(T05.mean(1), T15.mean(1)), 3))
    g15 = load_res("theta0g_m15", 0)["gsm8k"]["acc"]
    for a in arms15:
        r = load_res(f"m15_mix_{a}_s0", P["mix_steps"]); print(f"1.5B {a:12s} holdout gain {np.mean([r['envs'][j]['acc'] - a15[j] for j in HU15]):+.4f} | GSM8K {r['gsm8k']['acc'] - g15:+.4f}")
'''),
md('### Release: the open artefacts'),
code('''
os.makedirs(f"release_{P['name']}", exist_ok=True); import shutil; shutil.copy("../lab/envs.py", f"release_{P['name']}/envworth_envs.py")
pd.DataFrame(T, index=TU, columns=TARGETS).to_csv(f"release_{P['name']}/transfer_atlas_{MAIN}.csv")
json.dump(dict(bands=B, price_tags=px["stats"], cos_raw=px["cos_raw"], envs=px["envs"]), open(f"release_{P['name']}/price_tags_{MAIN}.json", "w"))
print(os.listdir(f"release_{P['name']}")); df, spent = local.ledger(); print(df.groupby("fn").usd.sum().round(2), f"\\nTOTAL SPENT ${spent:.2f} of ${P['cap']:.0f}")
'''),
md('''
### Report skeleton
1. Pack card (26 envs, bands, usable) · 2. Atlas + reliability (H1) + structure (H2) · 3. Price tags vs measured transfer (H3), LOEO, baselines · 4. Selection payoff with CIs and GSM8K (H4) · 5. Portability (H5) · 6. Negative results and limits.
'''),
])
print("ok")
