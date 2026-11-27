"""Atlas + pricing analysis (pure numpy/pandas; runs on your laptop)."""
import numpy as np


def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):                       # average ranks for ties
        m = x == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0: return float("nan")
    return float(np.corrcoef(rank(a[ok]), rank(b[ok]))[0, 1])


def transfer_matrix(acc, acc0, train_envs, target_envs):
    """acc[run_env][target_env] -> T[i,j] = acc_j(theta_i) - acc_j(theta0). Rows: train envs, cols: targets."""
    return np.array([[acc[i][j] - acc0[j] for j in target_envs] for i in train_envs])


def column_center(T):
    return T - T.mean(0, keepdims=True)


def offdiag_mask(train_envs, target_envs):
    return np.array([[i != j for j in target_envs] for i in train_envs])


def reliability(T1, T2, mask, centered=True):
    """Test-retest: Spearman between two independent training seeds over off-diagonal entries (pooled) and per target."""
    A, B = (column_center(T1), column_center(T2)) if centered else (T1, T2)
    pooled = spearman(A[mask], B[mask])
    per = [spearman(A[mask[:, j], j], B[mask[:, j], j]) for j in range(A.shape[1]) if mask[:, j].sum() >= 4]
    return pooled, float(np.nanmean(per))


def participation_ratio(M):
    s = np.linalg.svd(M - M.mean(0, keepdims=True), compute_uv=False) ** 2
    return float(s.sum() ** 2 / (s ** 2).sum())


def per_target_spearman(pred, T, mask):
    """For each target j: how well does `pred[:, j]` rank the training envs by their measured transfer to j?"""
    out = []
    for j in range(T.shape[1]):
        m = mask[:, j]
        if m.sum() >= 4: out.append(spearman(pred[m, j], T[m, j]))
    return np.array(out)


def boot_mean(x, B=4000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; rng = np.random.default_rng(seed)
    if len(x) == 0: return float("nan"), float("nan"), float("nan")
    m = [rng.choice(x, len(x)).mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_boot_diff(a, b, B=4000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); return boot_mean(d, B, seed)


def greedy_select(S, m, mode="fl"):
    """S[i, j] >= 0: value of training env i for target j. mode 'fl' = facility location (best teacher per target), 'sum' = additive."""
    chosen = []
    for _ in range(m):
        best, bi = -1, None
        for i in range(S.shape[0]):
            if i in chosen: continue
            sel = chosen + [i]
            v = S[sel].max(0).sum() if mode == "fl" else S[sel].sum(0).sum()
            if v > best + 1e-12: best, bi = v, i
        chosen.append(bi)
    return chosen


def loeo_predict(X, T, mask):
    """Leave-one-environment-out linear fit. X: (n_feat, I, J) feature tensors aligned with T (I train envs x J targets, same env list).
    Entries involving env e (as row or column) are held out together; returns predictions for all masked entries."""
    I, J = T.shape; pred = np.full((I, J), np.nan)
    for e in range(min(I, J)):
        tr = mask.copy(); tr[e, :] = False; tr[:, e] = False
        A = np.stack([f[tr] for f in X] + [np.ones(tr.sum())], 1); w, *_ = np.linalg.lstsq(A, T[tr], rcond=None)
        te = np.zeros_like(mask); te[e, :] = mask[e, :]; te[:, e] = mask[:, e]
        pred[te] = np.stack([f[te] for f in X] + [np.ones(te.sum())], 1) @ w
    return pred


CHANCE = {"parens": 0.5, "logic": 0.5}


def bands_from_calib(res, lo_p=0.15, hi_p=0.85):
    """res[env][d] = {'p':..}. Chance-corrected pass-rate window -> difficulty band per env; 'usable' if any d has headroom both ways."""
    bands, usable, pbar = {}, {}, {}
    for e, tab in res.items():
        c = CHANCE.get(e, 0.0)
        pcc = {int(d): (v["p"] - c) / (1 - c) for d, v in tab.items()}
        ok = [d for d, p in pcc.items() if lo_p <= p <= hi_p]
        usable[e] = bool(ok)
        if ok: bands[e] = [min(ok), max(ok)]
        else:
            d = min(pcc, key=lambda k: abs(pcc[k] - 0.5)); bands[e] = [d, d]
        pbar[e] = float(np.mean([tab[str(d)]["p"] if str(d) in tab else tab[d]["p"] for d in range(bands[e][0], bands[e][1] + 1)]))
    return bands, usable, pbar
