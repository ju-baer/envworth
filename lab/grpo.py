"""Minimal exactly-on-policy GRPO (Dr.GRPO-style: mean-centred advantages, constant length normaliser), LoRA.
reward_mode: 'correct' (verifier), 'format' (answer-tag present; used ONLY to build the shared starting point theta0
without any correctness signal), 'random' (coin-flip reward; null control for transfer measurements)."""
import json, os, time, random
import numpy as np

DEFAULT = dict(name="run", base="Qwen/Qwen2.5-0.5B-Instruct", steps=60, n_prompts=16, group=8, max_new=320, lr=1e-4,
               lora_r=32, micro_bs=8, seed=0, spec={}, reward_mode="correct", save_every=10_000, save_merged=None)


def rewards_for(mode, items, texts, trunc, envs, rng):
    if mode == "format":
        return [float(envs.parse_answer(t) is not None and not tr) for t, tr in zip(texts, trunc)]
    if mode == "random":
        return [float(rng.random() < 0.5) for _ in texts]
    return [float(envs.is_correct(it, t) and not tr) for it, t, tr in zip(items, texts, trunc)]


def policy_gradient_step(model, ro, adv, micro_bs, max_new, B):
    """Accumulates the GRPO gradient for one rollout batch into .grad; returns number of samples used."""
    import torch
    from lab import modeling
    nz = [k for k in range(B) if abs(adv[k]) > 1e-8]
    if not nz:
        return 0
    adv_t = torch.tensor(adv, device="cuda")
    model.train()
    for s in range(0, len(nz), micro_bs):
        mb = torch.tensor(nz[s:s + micro_bs], device="cuda")
        lp = modeling.token_logps(model, ro["prompt_ids"][mb], ro["prompt_mask"][mb], ro["comp"][mb], ro["comp_mask"][mb])
        loss = -(adv_t[mb][:, None] * lp * ro["comp_mask"][mb]).sum() / (B * max_new)
        loss.backward()
    return len(nz)


def group_advantages(r, P, G):
    adv = []
    for g in range(P):
        grp = r[g * G:(g + 1) * G]; m = sum(grp) / G
        adv += [x - m for x in grp]
    return adv


def run_grpo(cfg, vol=None, root="/vol"):
    import torch
    from lab import envs, modeling
    c = {**DEFAULT, **cfg}
    torch.manual_seed(c["seed"]); rng = random.Random(c["seed"] + 999)
    os.makedirs(f"{root}/logs", exist_ok=True)
    tok, model = modeling.load(c["base"], lora={"r": c["lora_r"]})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=c["lr"], weight_decay=0.0)
    P, G = c["n_prompts"], c["group"]; B = P * G
    log = open(f"{root}/logs/{c['name']}.jsonl", "a")
    for step in range(c["steps"]):
        t0 = time.time()
        items = envs.make_batch(f"train{c['seed']}", step, P, c["spec"])
        prompts = [modeling.chat_text(tok, envs.build_messages(it)) for it in items]
        ro = modeling.rollout(model, tok, [p for p in prompts for _ in range(G)], c["max_new"])
        t_gen = time.time() - t0
        rep = [items[k // G] for k in range(B)]
        r = rewards_for(c["reward_mode"], rep, ro["texts"], ro["trunc"], envs, rng)
        adv = group_advantages(r, P, G)
        opt.zero_grad(set_to_none=True)
        n_up = policy_gradient_step(model, ro, adv, c["micro_bs"], c["max_new"], B)
        if n_up:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        log.write(json.dumps(dict(step=step, reward=float(np.mean(r)), len=float(np.mean(ro["lens"])), trunc=float(np.mean(ro["trunc"])),
                                  n_update=n_up, t_gen=round(t_gen, 1), sec=round(time.time() - t0, 1))) + "\n"); log.flush()
        if (step + 1) % c["save_every"] == 0 or step + 1 == c["steps"]:
            model.save_pretrained(f"{root}/ckpt/{c['name']}/step_{step + 1}")
    log.close()
    if c["save_merged"]:
        merged = model.merge_and_unload()
        merged.save_pretrained(c["save_merged"]); tok.save_pretrained(c["save_merged"])
    if vol is not None:
        vol.commit()
    return {"name": c["name"]}
