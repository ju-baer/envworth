"""Notebook-side helpers (laptop / VS Code kernel; no GPU)."""
import json, os, subprocess, time
import modal
from lab import profiles


def _p(): return profiles.get()
def fn(name): return modal.Function.from_name(profiles.app_name(_p()), name)
def runs_file(): return f"runs_{_p()['name']}.json"
def _load(): return json.load(open(runs_file())) if os.path.exists(runs_file()) else {}


def launch(fn_name, cfg, key):
    call = fn(fn_name).spawn(cfg)
    runs = _load(); runs[key] = dict(call_id=call.object_id, fn=fn_name, t=time.time()); json.dump(runs, open(runs_file(), "w"), indent=1)
    return call.object_id


def status(prefix=""):
    rows = {}
    for k, v in _load().items():
        if not k.startswith(prefix): continue
        try:
            modal.FunctionCall.from_id(v["call_id"]).get(timeout=0); rows[k] = "done"
        except TimeoutError: rows[k] = f"running ({(time.time() - v['t']) / 60:.0f} min)"
        except Exception as e: rows[k] = f"FAILED: {type(e).__name__}: {str(e)[:120]}"
    return rows


def queue(fn_name, jobs, max_parallel=6, poll=40):
    """jobs: list of (key, cfg). Keeps <= max_parallel containers alive; skips jobs already launched under the same key."""
    done_keys = set(_load()); todo = [(k, c) for k, c in jobs if k not in done_keys]
    while todo:
        running = [k for k, v in status().items() if v.startswith("running")]
        while todo and len(running) < max_parallel:
            k, c = todo.pop(0); launch(fn_name, c, k); running.append(k)
        if todo: time.sleep(poll)
    return wait([k for k, _ in jobs])


def wait(keys, every=45):
    keys = set(keys)
    while True:
        s = {k: v for k, v in status().items() if k in keys}
        if not any(v.startswith("running") for v in s.values()):
            bad = {k: v for k, v in s.items() if v.startswith("FAILED")}
            return bad or "all done"
        time.sleep(every)


def pull(vol_path):
    local = os.path.join("results", _p()["name"], vol_path.strip("/")); os.makedirs(local, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", profiles.vol_name(_p()), vol_path, local], check=True)


def find(pattern, must="", root=None):
    import glob
    root = root or os.path.join("results", _p()["name"])
    return [f for f in sorted(glob.glob(f"{root}/**/{pattern}", recursive=True)) if must in f]


def ledger():
    import pandas as pd
    vol = modal.Volume.from_name(profiles.vol_name(_p())); rows = []
    try:
        for e in vol.listdir("/ledger"): rows.append(json.loads(b"".join(vol.read_file(e.path))))
    except Exception: pass
    df = pd.DataFrame(rows); return df, (float(df.usd.sum()) if len(df) else 0.0)
