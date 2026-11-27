"""Modal app for ENVWORTH. Deploy per profile:  ENVWORTH_PROFILE=pilot modal deploy modal_app.py   (notebook 00 does it).
Volume layout: /theta0/<tag> (format-warmed start), /ckpt/<run>/step_k (LoRA), /logs, /eval, /ledger, /hf."""
import json, os
import modal
from lab import profiles

PROFILE = profiles.get(os.environ.get("ENVWORTH_PROFILE", "pilot"))
GPU = os.environ.get("ENVWORTH_GPU", PROFILE["gpu"])
CAP = float(os.environ.get("ENVWORTH_CAP", PROFILE["cap"]))

app = modal.App(profiles.app_name(PROFILE))
vol = modal.Volume.from_name(profiles.vol_name(PROFILE), create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0", "numpy", "datasets==3.2.0")
         .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false", "ENVWORTH_GPU": GPU, "ENVWORTH_PROFILE": PROFILE["name"]})
         .add_local_python_source("lab"))
KW = dict(image=image, volumes={"/vol": vol})
GPUKW = dict(gpu=GPU, **KW)


def _save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: json.dump(obj, f)


def _load_model(cfg, m=None):
    from lab import modeling
    ad = f"/vol/ckpt/{m['name']}/step_{m['ckpt']}" if m and m.get("ckpt") else None
    return modeling.load(cfg["base"], adapter=ad)


@app.function(timeout=1800, **KW)
def warmup(models):
    from huggingface_hub import snapshot_download
    for m in models: snapshot_download(m)
    vol.commit(); return models


@app.function(timeout=3600, **GPUKW)
def smoke(cfg):
    """3 GRPO steps -> seconds/step (cost calibration)."""
    from lab import cost, grpo
    nm = "smoke_" + cfg["tag"]
    with cost.track(vol, "smoke", GPU, CAP, cfg["tag"]):
        grpo.run_grpo({**cfg, "name": nm, "steps": 3}, vol)
        recs = [json.loads(l) for l in open(f"/vol/logs/{nm}.jsonl")]
    vol.commit(); return recs


@app.function(timeout=2 * 3600, **GPUKW)
def format_warmup(cfg):
    """Format-only RL (reward = well-formed <answer> tag; NO correctness signal) -> merged theta0 shared by every arm."""
    from lab import cost, grpo
    nm = f"warm_{cfg['tag']}"
    with cost.track(vol, "warmup", GPU, CAP, cfg["tag"]):
        grpo.run_grpo({**cfg, "name": nm, "reward_mode": "format", "save_merged": f"/vol/theta0/{cfg['tag']}", "base": cfg["hf"]}, vol)
        recs = [json.loads(l) for l in open(f"/vol/logs/{nm}.jsonl")]
    return dict(first=sum(r["reward"] for r in recs[:5]) / 5, last=sum(r["reward"] for r in recs[-5:]) / 5, steps=len(recs))


@app.function(timeout=2 * 3600, **GPUKW)
def calibrate(cfg):
    """Pass rate of theta0 per (env, difficulty) -> difficulty bands."""
    import numpy as np
    from lab import cost, envs, modeling, grpo
    import random
    with cost.track(vol, "calibrate", GPU, CAP, cfg["tag"]):
        tok, model = _load_model(cfg); res = {}
        for e in cfg["envs"]:
            res[e] = {}
            for d in range(1, cfg["dmax"] + 1):
                its = [envs.make_item(e, d, i, ns="sweep") for i in range(cfg["n_items"])]
                outs = modeling.generate(model, tok, [modeling.chat_text(tok, envs.build_messages(i)) for i in its], n=cfg["n"], max_new=cfg.get("max_new", 320))
                ok = [[envs.is_correct(it, o["text"]) and not o["truncated"] for o in os_] for it, os_ in zip(its, outs)]
                res[e][d] = dict(p=float(np.mean(ok)), len=float(np.mean([o["n_tokens"] for os_ in outs for o in os_])))
        _save(f"/vol/eval/calib_{cfg['tag']}.json", res)
    return res


@app.function(timeout=4 * 3600, **GPUKW)
def train_run(cfg):
    from lab import cost, grpo
    with cost.track(vol, "train", GPU, CAP, cfg["name"]):
        return grpo.run_grpo(cfg, vol)


@app.function(timeout=2 * 3600, **GPUKW)
def eval_models(cfg):
    """cfg: base, bands, env_list, n_items, gsm8k_n, models=[{name, ckpt|None}]. One JSON per model on the Volume."""
    import torch
    from lab import cost, evalenv
    with cost.track(vol, "eval", GPU, CAP, cfg.get("tag", "ev")):
        for m in cfg["models"]:
            tok, model = _load_model(cfg, m)
            out = {"envs": evalenv.eval_envs(model, tok, cfg["bands"], cfg["env_list"], cfg["n_items"])}
            if cfg.get("gsm8k_n"): out["gsm8k"] = evalenv.eval_gsm8k(model, tok, cfg["gsm8k_n"])
            _save(f"/vol/eval/res_{m['name']}_{m.get('ckpt') or 0}.json", out)
            del model; torch.cuda.empty_cache()
        vol.commit()
    return [m["name"] for m in cfg["models"]]


@app.function(timeout=2 * 3600, **GPUKW)
def proxies(cfg):
    from lab import cost, proxies as px
    with cost.track(vol, "proxies", GPU, CAP, cfg["tag"]):
        out = px.run_proxies(cfg["base"], cfg["bands"], cfg["env_list"], n_batches=cfg.get("n_batches", 2))
        _save(f"/vol/eval/proxies_{cfg['tag']}.json", out)
    return {"envs": len(out["envs"])}
