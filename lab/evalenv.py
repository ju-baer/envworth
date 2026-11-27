"""Per-environment evaluation (greedy => paired, low-noise) and an external GSM8K check."""
import re
import numpy as np
from lab import envs, modeling


def eval_envs(model, tok, bands, env_list, n_items=160, max_new=320):
    items = []
    for e in env_list:
        items += [(e, it) for it in envs.eval_items(e, bands[e], n_items)]
    prompts = [modeling.chat_text(tok, envs.build_messages(it)) for _, it in items]
    outs = [o[0] for o in modeling.generate(model, tok, prompts, n=1, max_new=max_new, greedy=True)]
    res = {e: {"ok": [], "len": []} for e in env_list}
    for (e, it), o in zip(items, outs):
        res[e]["ok"].append(int(envs.is_correct(it, o["text"]) and not o["truncated"])); res[e]["len"].append(o["n_tokens"])
    return {e: {"acc": float(np.mean(v["ok"])), "ok": v["ok"], "len": float(np.mean(v["len"]))} for e, v in res.items()}


def _num(text):
    m = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    if not m:
        return None
    n = re.findall(r"-?\d[\d,]*\.?\d*", m[-1])
    try:
        return float(n[0].replace(",", "")) if n else None
    except ValueError:
        return None


def eval_gsm8k(model, tok, n=500, max_new=384):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
    prompts = [modeling.chat_text(tok, envs.build_messages(r["question"])) for r in ds]
    outs = [o[0] for o in modeling.generate(model, tok, prompts, n=1, max_new=max_new, greedy=True)]
    gold = [float(r["answer"].split("####")[-1].strip().replace(",", "")) for r in ds]
    ok = [int(_num(o["text"]) is not None and abs(_num(o["text"]) - g) < 1e-6 and not o["truncated"]) for o, g in zip(outs, gold)]
    return {"acc": float(np.mean(ok)), "ok": ok}
