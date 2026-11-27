"""Training-free environment 'price tags', computed from theta0 only (minutes, cents):
  learnability : p_hat (pass rate), mixed (fraction of GRPO groups with mixed outcomes = groups that carry gradient), mean length
  alignment    : cosine between per-environment GRPO gradients w.r.t. a fixed LoRA parametrisation (raw and sign versions)
  hidden       : cosine of mean mid-layer prompt representations (centred across envs)  [baseline proxy]
  reliability  : split-half cosine of each env's own gradient (ceiling for the alignment measure)"""
import numpy as np
import torch
from lab import envs, modeling, grpo


def _flat_grad(model):
    return torch.cat([p.grad.detach().flatten().float() for n, p in model.named_parameters()
                      if p.requires_grad and "lora_B" in n and p.grad is not None]).cpu()


def _cos_matrix(V):
    V = torch.stack(V); V = V / (V.norm(dim=1, keepdim=True) + 1e-12)
    return (V @ V.T).numpy()


def run_proxies(base, bands, env_list, n_batches=2, P=16, G=8, max_new=320, hidden_n=48):
    import random
    torch.manual_seed(1234)                                   # same LoRA-A projection for every environment
    tok, model = modeling.load(base, lora={"r": 32})
    B = P * G; stats, grads, hid = {}, {}, {}
    for e in env_list:
        gs, ps, mixed, lens, trunc = [], [], [], [], []
        for b in range(n_batches):
            items = envs.make_batch(f"prox{b}", 0, P, {e: bands[e]})
            prompts = [modeling.chat_text(tok, envs.build_messages(it)) for it in items]
            ro = modeling.rollout(model, tok, [p for p in prompts for _ in range(G)], max_new)
            r = grpo.rewards_for("correct", [items[k // G] for k in range(B)], ro["texts"], ro["trunc"], envs, random.Random(0))
            adv = grpo.group_advantages(r, P, G)
            model.zero_grad(set_to_none=True)
            n_up = grpo.policy_gradient_step(model, ro, adv, 8, max_new, B)
            gs.append(_flat_grad(model) if n_up else torch.zeros(1))
            ps.append(np.mean(r)); lens.append(np.mean(ro["lens"])); trunc.append(np.mean(ro["trunc"]))
            mixed.append(np.mean([0 < np.mean(r[g * G:(g + 1) * G]) < 1 for g in range(P)]))
        if gs[0].numel() == gs[1].numel():
            rel = float(torch.nn.functional.cosine_similarity(gs[0], gs[1], dim=0)) if gs[0].numel() > 1 else 0.0
            grads[e] = (gs[0] + gs[1]) / 2
        else:
            rel, grads[e] = 0.0, gs[0] if gs[0].numel() > 1 else gs[1]
        stats[e] = dict(p=float(np.mean(ps)), mixed=float(np.mean(mixed)), len=float(np.mean(lens)), trunc=float(np.mean(trunc)), rel=rel)
        its = envs.eval_items(e, bands[e], hidden_n, ns="proxh")
        h = modeling.last_token_hidden(model, tok, [modeling.chat_text(tok, envs.build_messages(i)) for i in its])
        hid[e] = h.mean(0)[len(h[0]) // 2]
        model.zero_grad(set_to_none=True)
    size = max(g.numel() for g in grads.values())
    V = [grads[e] if grads[e].numel() == size else torch.zeros(size) for e in env_list]
    H = [hid[e] for e in env_list]; Hc = [h - torch.stack(H).mean(0) for h in H]
    return dict(envs=list(env_list), stats=stats, cos_raw=_cos_matrix(V).tolist(),
                cos_sign=_cos_matrix([torch.sign(v) for v in V]).tolist(), hid_cos=_cos_matrix(Hc).tolist())
