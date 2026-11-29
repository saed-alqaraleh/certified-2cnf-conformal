"""Evaluation, statistical inference, model selection and mathematical verification.
Extracted from the frozen research implementation. See docs/SOURCE_PROVENANCE.md.
"""


import argparse


import concurrent.futures as cf


import hashlib


import importlib.util


import itertools


import json


import math


import multiprocessing as mp


import os


import platform


import shutil


import sys


import time


import unicodedata


from collections import defaultdict


from dataclasses import dataclass, field


from datetime import datetime, timezone


from pathlib import Path


import numpy as np


SCRIPT_VERSION = "phaseB-1.0.3"


EPS_GRID = (0.05, 0.10, 0.15, 0.20)


PRIMARY_EPS = 0.10


PWD_GRID = (5e-4, 1e-3, 1e-2, 5e-2)


GAMMA_GRID = (0.0, 0.05, 0.15, 0.50, 99.0)  # 99.0 is the "unconstrained" cap used by the Pro suite


SEED_MODEL = 11


SEEDS_SENS = (23, 37)


SEED_BOOT = 20261121


SEED_E4 = 20261122


SEED_E3 = 20261123


SEED_TUNEHALF = 20261124


SEED_E6 = 20261125


B_PRIMARY = 10000


B_SECONDARY = 2000


E4_R = 1000


E3_N_Q28 = 50


MAX_DPLL_CALLS = 4096


SCORE_ARMS = ("BOX_M0", "2CNF_M0", "BOX_WR", "RD_WR", "RD_PERM")  # score calibration protocol: calibrated on the score


MEM_ARMS = ("BOX_M0", "2CNF_M0", "BOX_WR", "RD_WR", "RD_PERM", "CDIOC", "LP_RESTRICTED")


PRIMARY_CONTRASTS = (("BOX_M0|mem", "RD_WR|mem"), ("2CNF_M0|mem", "RD_WR|mem"),
                     ("RD_PERM|mem", "RD_WR|mem"), ("CDIOC|mem", "RD_WR|mem"))


DRAFT_NAMES = {"BOX_M0|score": "IO_CP_M0", "2CNF_M0|score": "2CNF_M0", "BOX_WR|score": "IO_CP_WR",
               "RD_WR|score": "RD_2CNF_WR", "RD_PERM|score": "RD_2CNF_Perm"}


LOGFILE = None


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def atomic_write(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def write_json(p, x):
    atomic_write(p, (json.dumps(x, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default) + "\n").encode("utf8"))


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def tlog(msg):
    line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    if LOGFILE is not None:
        with open(LOGFILE, "a", encoding="utf8") as h:
            h.write(line + "\n")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Checkpoints:
    """Key-value store of finished work units; JSON for small results, NPZ for arrays."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key, ext):
        safe = key.replace("/", "__").replace("|", "-").replace(" ", "_")
        return self.root / f"{safe}.{ext}"

    def has(self, key):
        return self._p(key, "json").exists() or self._p(key, "npz").exists()

    def get(self, key):
        pj, pn = self._p(key, "json"), self._p(key, "npz")
        if pj.exists():
            return read_json(pj)
        if pn.exists():
            with np.load(pn, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        return None

    def put(self, key, obj):
        if isinstance(obj, dict) and obj and all(isinstance(v, np.ndarray) for v in obj.values()):
            tmp = self._p(key, "npz.tmp.npz")
            np.savez_compressed(tmp, **obj)
            os.replace(tmp, self._p(key, "npz"))
        else:
            write_json(self._p(key, "json"), obj)
        return obj


def environment_record():
    rec = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
           "cpu_count": os.cpu_count(), "script_version": SCRIPT_VERSION}
    for mod in ("scipy", "torch", "sentence_transformers", "transformers", "sklearn", "pandas"):
        try:
            m = importlib.import_module(mod)
            rec[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            rec[mod] = None
    try:
        import torch
        rec["cuda_available"] = bool(torch.cuda.is_available())
        rec["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        rec["cuda_available"] = None
    return rec


def norm_text(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())


@dataclass
class Bundle:
    name: str
    X: np.ndarray                 # (R, d) region features
    region_cluster: np.ndarray    # (R,) cluster index
    unit_vec: np.ndarray          # (U, q) int8 observed label vectors
    unit_region: np.ndarray       # (U,) region index of each unit
    cluster_group: np.ndarray     # (C,) bootstrap group index
    cand_region: np.ndarray = None  # (K,) region whose set is probed
    cand_a: np.ndarray = None       # (K, q)
    cand_b: np.ndarray = None       # (K, q)
    cluster_ids: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def q(self):
        return self.unit_vec.shape[1]

    @property
    def n_clusters(self):
        return len(self.cluster_group)

    def unit_cluster(self):
        return self.region_cluster[self.unit_region]

    def cluster_unit_lists(self):
        out = [[] for _ in range(self.n_clusters)]
        for u, c in enumerate(self.unit_cluster()):
            out[c].append(u)
        return [np.asarray(x, dtype=int) for x in out]


def subset_bundle(b, clusters, name=None):
    clusters = np.asarray(sorted(clusters), dtype=int)
    cmap = -np.ones(b.n_clusters, dtype=int)
    cmap[clusters] = np.arange(len(clusters))
    rmask = cmap[b.region_cluster] >= 0
    ridx = np.where(rmask)[0]
    rmap = -np.ones(len(b.region_cluster), dtype=int)
    rmap[ridx] = np.arange(len(ridx))
    umask = rmask[b.unit_region]
    nb = Bundle(name or b.name, b.X[ridx], cmap[b.region_cluster[ridx]], b.unit_vec[umask], rmap[b.unit_region[umask]],
                b.cluster_group[clusters], cluster_ids=[b.cluster_ids[c] for c in clusters] if b.cluster_ids else [])
    if b.cand_region is not None and len(b.cand_region):
        kmask = rmask[b.cand_region]
        nb.cand_region, nb.cand_a, nb.cand_b = rmap[b.cand_region[kmask]], b.cand_a[kmask], b.cand_b[kmask]
    nb.extra = {"region_index": ridx}
    return nb


def concat_bundles(bs, name):
    X, rc, uv, ur, cg, cr, ca, cb, ids = [], [], [], [], [], [], [], [], []
    roff = coff = goff = 0
    for b in bs:
        X.append(b.X); rc.append(b.region_cluster + coff); uv.append(b.unit_vec); ur.append(b.unit_region + roff)
        cg.append(b.cluster_group + goff); ids += list(b.cluster_ids)
        if b.cand_region is not None and len(b.cand_region):
            cr.append(b.cand_region + roff); ca.append(b.cand_a); cb.append(b.cand_b)
        roff += len(b.region_cluster); coff += b.n_clusters; goff += int(b.cluster_group.max()) + 1
    q = bs[0].q
    return Bundle(name, np.vstack(X), np.concatenate(rc), np.vstack(uv), np.concatenate(ur), np.concatenate(cg),
                  np.concatenate(cr) if cr else np.zeros(0, int), np.vstack(ca) if ca else np.zeros((0, q), np.int8),
                  np.vstack(cb) if cb else np.zeros((0, q), np.int8), ids)


def bundle_docs(b, Y_override=None):
    """Regions grouped by cluster as (X_docs, Y_docs) for the original trainers; one row per unit."""
    X_docs, Y_docs = [], []
    Y = b.unit_vec if Y_override is None else Y_override
    for units in b.cluster_unit_lists():
        X_docs.append(b.X[b.unit_region[units]].astype(np.float64))
        Y_docs.append(Y[units].astype(np.float64))
    return X_docs, Y_docs


def fit_wr(pro, fit_b, tune_b, q, seed, pwd, cap, m0, epochs, Yfit=None, Ytune=None):
    Xf, Yf = bundle_docs(fit_b, Yfit)
    Xt, Yt = bundle_docs(tune_b, Ytune)
    model, _ = pro.fit_pairwise_pll_pairs(Xf, Yf, Xt, Yt, q, seed, 1e-4, pwd, init_m0=m0, pos_cap=cap, epochs=epochs)
    return model


def fit_wr_joint(pro, fit_b, tune_b, q, seed, pwd, cap, m0, epochs, unary_wd=1e-4, batch_size=256, lr=3e-3):
    """Copy of pro.fit_pairwise_pll_pairs in which the unary head (W_u, b_u) is also trained (E5a)."""
    sig, bce = pro.sigmoid, pro.bce_with_logits_sum
    Xf, Yf = bundle_docs(fit_b)
    Xt, Yt = bundle_docs(tune_b)
    xf, yf, wf = pro.flatten_doc_pairs(Xf, Yf)
    xt, yt, wt = pro.flatten_doc_pairs(Xt, Yt)
    model = pro.PairwisePLLPairModel(xf.shape[1], q, seed=seed, init_m0=m0, pos_cap=cap)
    p_marg = np.clip((yf * wf[:, None]).sum(0) / wf.sum(), 1e-4, 1 - 1e-4)
    co = ((yf[:, model.u_idx] * yf[:, model.v_idx]) * wf[:, None]).sum(0) / wf.sum()
    model.b_p = np.minimum(np.clip(np.log((co + 1e-4) / (p_marg[model.u_idx] * p_marg[model.v_idx] + 1e-4)), -2.5, 2.5), cap)
    params = ["W_u", "b_u", "W_p", "b_p"]
    ms = {k: np.zeros_like(getattr(model, k)) for k in params}
    vs = {k: np.zeros_like(getattr(model, k)) for k in params}

    def tune_loss():
        u, W = model.predict_potentials(xt)
        return float((bce(u + np.einsum("bij,bj->bi", W, yt), yt) * wt).sum() / wt.sum())

    best, best_state, step = tune_loss(), model.copy_state(), 0
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(xf))
        for lo in range(0, len(perm), batch_size):
            idx = perm[lo:lo + batch_size]
            xb, yb, wb = xf[idx], yf[idx], wf[idx]
            raw = xb @ model.W_p + model.b_p[None, :]
            act = (raw <= model.pos_cap).astype(np.float64)
            u, W = model.predict_potentials(xb)
            g = (sig(u + np.einsum("bij,bj->bi", W, yb)) - yb) * (wb / wb.sum())[:, None]
            gp = (g[:, model.u_idx] * yb[:, model.v_idx] + g[:, model.v_idx] * yb[:, model.u_idx]) * act
            grads = {"W_u": xb.T @ g, "b_u": g.sum(0), "W_p": xb.T @ gp, "b_p": gp.sum(0)}
            wds = {"W_u": unary_wd, "b_u": 0.0, "W_p": pwd, "b_p": pwd * 0.1}
            step += 1
            bc1, bc2 = 1 - 0.9 ** step, 1 - 0.999 ** step
            for k in params:
                ms[k] = 0.9 * ms[k] + 0.1 * grads[k]
                vs[k] = 0.999 * vs[k] + 0.001 * grads[k] ** 2
                upd = (ms[k] / bc1) / (np.sqrt(vs[k] / bc2) + 1e-8) + (wds[k] * getattr(model, k) if wds[k] > 0 else 0)
                setattr(model, k, getattr(model, k) - lr * upd)
            model.b_p = np.minimum(model.b_p, model.pos_cap)
        cur = tune_loss()
        if cur < best:
            best, best_state = cur, model.copy_state()
    model.load_state(best_state)
    return model


def model_param_hash(model):
    h = hashlib.sha256()
    for k in ("W_u", "b_u", "W_p", "b_p"):
        if hasattr(model, k):
            h.update(np.ascontiguousarray(getattr(model, k), dtype=np.float64).tobytes())
    if hasattr(model, "pos_cap"):
        h.update(str(float(model.pos_cap)).encode())
    return h.hexdigest()


def save_model(path, model):
    arrs = {k: np.asarray(getattr(model, k)) for k in ("W_u", "b_u", "W_p", "b_p") if hasattr(model, k)}
    if hasattr(model, "pos_cap"):
        arrs["pos_cap"] = np.asarray([model.pos_cap])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrs)
    return model_param_hash(model)


def load_model(pro, path, kind):
    z = np.load(path)
    q = z["W_u"].shape[1]
    if kind == "m0":
        m = pro.MarginalM0PairModel(z["W_u"].shape[0], q)
        m.W_u, m.b_u = z["W_u"].copy(), z["b_u"].copy()
    else:
        m = pro.PairwisePLLPairModel(z["W_u"].shape[0], q, pos_cap=float(z["pos_cap"][0]))
        m.W_u, m.b_u, m.W_p, m.b_p = z["W_u"].copy(), z["b_u"].copy(), z["W_p"].copy(), z["b_p"].copy()
    return m


def m0_logits(m0, X):
    return m0.predict_logits(X.astype(np.float64))


def rd_bounds(pro, model, X, n_workers):
    u, W = model.predict_potentials(X.astype(np.float64))
    q = u.shape[1]
    bsz = 64 if q <= 28 else (16 if q <= 60 else 4)
    return u, W, pro._parallel_roof_dual_all(u, W, batch_sz=bsz, n_workers=n_workers)


class QuantileMLP:
    """One hidden layer (16 ReLU units) quantile regressor trained with the pinball loss (Adam)."""

    def __init__(self, d, seed, hidden=16):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1 / math.sqrt(d), (d, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, 1 / math.sqrt(hidden), hidden)
        self.b2 = 0.0

    def predict(self, X):
        return np.maximum(X @ self.W1 + self.b1, 0) @ self.w2 + self.b2

    def fit(self, X, y, w, level, epochs=500, lr=1e-3, wd=1e-4):
        w = w / w.sum()
        order = np.argsort(y)
        cw = np.cumsum(w[order])
        self.b2 = float(y[order][np.searchsorted(cw, level)])
        params = ["W1", "b1", "w2", "b2"]
        m = {k: np.zeros_like(np.asarray(getattr(self, k), dtype=float)) for k in params}
        v = {k: np.zeros_like(m[k]) for k in params}
        for t in range(1, epochs + 1):
            h = X @ self.W1 + self.b1
            a = np.maximum(h, 0)
            r = y - (a @ self.w2 + self.b2)
            gpred = -np.where(r > 0, level, level - 1.0) * w        # d pinball / d prediction
            g = {"w2": a.T @ gpred, "b2": np.asarray(gpred.sum())}
            gh = np.outer(gpred, self.w2) * (h > 0)
            g["W1"], g["b1"] = X.T @ gh + wd * self.W1, gh.sum(0)
            for k in params:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                upd = (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
                setattr(self, k, np.asarray(getattr(self, k)) - lr * upd if k != "b2" else float(self.b2 - lr * float(upd)))
        return self


def cdioc_targets(s_units, y_units):
    pos = np.where(y_units == 1, s_units, np.inf).min(1)
    neg = np.where(y_units == 0, s_units, -np.inf).max(1)
    fin = np.concatenate([pos[np.isfinite(pos)], neg[np.isfinite(neg)]])
    lo, hi = (fin.min() - 1.0, fin.max() + 1.0) if len(fin) else (-10.0, 10.0)
    return np.clip(pos, lo, hi), np.clip(neg, lo, hi)


def fit_cdioc(tune_b, u0_tune_regions, eps, seed):
    """Quantile regressions of Algorithm 3 on the tune split (I2); level eps/2 for both thresholds."""
    s_units = u0_tune_regions[tune_b.unit_region]
    pos, neg = cdioc_targets(s_units, tune_b.unit_vec)
    w = 1.0 / np.bincount(tune_b.unit_cluster())[tune_b.unit_cluster()]
    Xu = tune_b.X[tune_b.unit_region].astype(np.float64)
    q_out = QuantileMLP(Xu.shape[1], seed).fit(Xu, pos, w, eps / 2)          # t_out: eps/2-quantile of min positive score
    q_in = QuantileMLP(Xu.shape[1], seed + 1).fit(Xu, -neg, w, eps / 2)      # t_in = -(eps/2-quantile of -max negative)
    return {"q_out": q_out, "q_in": q_in}


def cdioc_thresholds(cd, X):
    return -cd["q_in"].predict(X.astype(np.float64)), cd["q_out"].predict(X.astype(np.float64))


@dataclass
class Tables:
    u0: np.ndarray            # (R, q) M0 logits
    B_wr: np.ndarray = None   # (R, q, q, 2, 2)
    S_wr: np.ndarray = None   # (U,) WR score of each unit vector
    B_pm: np.ndarray = None
    S_pm: np.ndarray = None
    t_in: dict = None         # eps -> (R,)
    t_out: dict = None
    support: np.ndarray = None  # (S, q) LP_RESTRICTED support


def regret_table(u0):
    r = np.empty(u0.shape + (2,))
    r[..., 0] = np.maximum(u0, 0.0)
    r[..., 1] = np.maximum(u0, 0.0) - u0
    return r


def unary_bound_table(B):
    """U*_j(b) = max_{k != j, b'} B[j, k, b, b'] (diagonal entries are -inf)."""
    return B.max(axis=(2, 4)) if B.ndim == 5 else B.max(axis=(1, 3))


def pair_gather(T, regions, Y, J, K):
    """T[regions, J, K, Y[:, J], Y[:, K]] for all triu pairs; returns (U, P)."""
    return T[regions[:, None], J[None, :], K[None, :], Y[:, J], Y[:, K]]


def unit_scores(b, tb, arms_mem=MEM_ARMS, eps_list=EPS_GRID):
    """Calibration scores per unit. Keys 'ARM|score' (score calibration protocol) and 'ARM|mem' (membership score)."""
    q = b.q
    J, K = np.triu_indices(q, 1)
    Y = b.unit_vec.astype(int)
    reg = b.unit_region
    out = {}
    rg = regret_table(tb.u0)[reg[:, None], np.arange(q)[None, :], Y]           # (U, q)
    out["BOX_M0|score"] = out["2CNF_M0|score"] = rg.sum(1)
    out["BOX_M0|mem"] = rg.max(1)
    srt = np.sort(rg, axis=1)
    out["2CNF_M0|mem"] = srt[:, -1] + srt[:, -2]
    for tag, B, S in (("WR", tb.B_wr, tb.S_wr), ("PERM", tb.B_pm, tb.S_pm)):
        if B is None:
            continue
        Q = B.max(axis=(1, 2, 3, 4))
        minpair = pair_gather(B, reg, Y, J, K).min(1)
        name = "RD_WR" if tag == "WR" else "RD_PERM"
        out[f"{name}|score"] = Q[reg] - S
        out[f"{name}|mem"] = Q[reg] - minpair
        if tag == "WR":
            Ust = unary_bound_table(B)                                          # (R, q, 2)
            out["BOX_WR|score"] = Q[reg] - S
            out["BOX_WR|mem"] = (Q[reg][:, None] - Ust[reg[:, None], np.arange(q)[None, :], Y]).max(1)
    if "CDIOC" in arms_mem and tb.t_in is not None:
        s = tb.u0[reg]
        for e in eps_list:
            tin, tout = tb.t_in[e][reg], tb.t_out[e][reg]
            a = np.where(Y == 1, tout[:, None] - s, -np.inf).max(1)
            c = np.where(Y == 0, s - tin[:, None], -np.inf).max(1)
            out[f"CDIOC|mem@{e:.2f}"] = np.maximum(a, c)
    if "LP_RESTRICTED" in arms_mem and tb.support is not None:
        keys = {row.tobytes() for row in tb.support.astype(np.int8)}
        insup = np.array([row.tobytes() in keys for row in b.unit_vec.astype(np.int8)])
        out["LP_RESTRICTED|mem"] = np.where(insup, rg.sum(1), np.inf)
    return out


def score_key(arm_mode, eps):
    return f"{arm_mode}@{eps:.2f}" if arm_mode.startswith("CDIOC") else arm_mode


def calibrate(pro, b, scores, arm_mode, eps):
    s = scores[score_key(arm_mode, eps)]
    lists = [s[u] for u in b.cluster_unit_lists()]
    return float(pro.calibrate_cluster_quantile(lists, eps))


def count_log2_volume_flagged(pro, q, tu, tp, max_calls=MAX_DPLL_CALLS):
    """Same algorithm as pro.count_2cnf_log2_volume; also returns whether any component used the bound."""
    for k in range(q):
        if not (tu[k, 0] or tu[k, 1]):
            return -np.inf, True, True
    undecided = [k for k in range(q) if tu[k, 0] and tu[k, 1]]
    if not undecided:
        return 0.0, True, False
    nb = {k: set() for k in undecided}
    for ia, j in enumerate(undecided):
        for k in undecided[ia + 1:]:
            if not np.all(tp[j, k]):
                nb[j].add(k)
                nb[k].add(j)
    seen, total, exact = set(), 0.0, True
    for root in undecided:
        if root in seen:
            continue
        comp, stack = [], [root]
        seen.add(root)
        while stack:
            c = stack.pop()
            comp.append(c)
            for n in nb[c]:
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        if len(comp) == 1:
            total += 1.0
            continue
        val = _count_component(pro, q, comp, tp, max_calls)
        if val[1]:
            total += val[0]
        else:
            exact = False
            total += pro.clique_and_edge_packing_upper_bound(comp, tp)
        if not np.isfinite(total):
            return -np.inf, True, True
    return float(total), exact, False


def _count_component(pro, q, comp, tp, max_calls):
    """Exact DPLL count of one component (code path of the original counter); (log2, exact_flag)."""
    m = len(comp)
    imp = [[[] for _ in range(2)] for _ in range(m)]
    adj = [0] * m
    for ia in range(m):
        for ib in range(ia + 1, m):
            va, vb = comp[ia], comp[ib]
            if not np.all(tp[va, vb]):
                adj[ia] |= 1 << ib
                adj[ib] |= 1 << ia
                for ba in (0, 1):
                    for bb in (0, 1):
                        if not tp[va, vb, ba, bb]:
                            imp[ia][ba].append((ib, 1 - bb))
                            imp[ib][bb].append((ia, 1 - ba))
    memo, calls, exceeded = {}, [0], [False]

    def solve(rem, val):
        if rem == 0:
            return 1
        calls[0] += 1
        if calls[0] > max_calls:
            exceeded[0] = True
            return 0
        iso, active, tmp, best, bdeg = 0, rem, rem, -1, -1
        while tmp:
            lsb = tmp & -tmp
            u = lsb.bit_length() - 1
            tmp ^= lsb
            d = (adj[u] & rem).bit_count()
            if d == 0:
                iso += 1
                active ^= lsb
            elif d > bdeg:
                bdeg, best = d, u
        if active == 0:
            return 1 << iso
        assigned = ((1 << m) - 1) ^ active
        key = (active, val & assigned)
        if key in memo:
            return memo[key] << iso
        tot = 0
        for bit in (0, 1):
            am = assigned | (1 << best)
            vm = (val & ~(1 << best)) | (bit << best)
            st, ok = [(best, bit)], True
            while st and ok:
                uv, uval = st.pop()
                for nv, req in imp[uv][uval]:
                    bb = 1 << nv
                    if am & bb:
                        if ((vm >> nv) & 1) != req:
                            ok = False
                            break
                    else:
                        am |= bb
                        vm = (vm & ~bb) | (req << nv)
                        st.append((nv, req))
            if ok:
                tot += solve(((1 << m) - 1) ^ am, vm)
                if exceeded[0]:
                    return 0
        memo[key] = tot
        return tot << iso

    cnt = solve((1 << m) - 1, 0)
    if exceeded[0]:
        return (np.nan, False)
    return (math.log2(cnt) if cnt > 0 else -np.inf, True)


def members(V, tu, tp):
    """Vectorized membership of rows of V in the closed 2-CNF structure (tu, tp)."""
    if len(V) == 0:
        return np.zeros(0, dtype=bool)
    q = tu.shape[0]
    V = V.astype(int)
    ok = tu[np.arange(q)[None, :], V].all(1)
    J, K = np.triu_indices(q, 1)
    return ok & tp[J[None, :], K[None, :], V[:, J], V[:, K]].all(1)


def box_struct(U):
    q = U.shape[0]
    tp = U[:, None, :, None] & U[None, :, None, :]
    tp[np.arange(q), np.arange(q)] = True
    return U.copy(), tp


def build_struct(pro, arm, ctx, tau):
    """Closed (tu, tp) for one region. ctx holds the region's tables: rg (q,2), D_wr/D_pm (q,q,2,2), DU (q,2), cd."""
    q = ctx["q"]
    off = ~np.eye(q, dtype=bool)[:, :, None, None]
    if arm == "BOX_M0":
        return box_struct(ctx["rg"] <= tau)
    if arm == "2CNF_M0":
        U = ctx["rg"] <= tau
        P = ((ctx["rg"][:, None, :, None] + ctx["rg"][None, :, None, :]) <= tau) | ~off
        _, tu, tp = pro.tarjan_2sat_closure(q, U, P)
        return tu, tp
    if arm == "BOX_WR":
        return box_struct(ctx["DU_wr"] <= tau)
    if arm in ("RD_WR", "RD_PERM"):
        D, DU = (ctx["D_wr"], ctx["DU_wr"]) if arm == "RD_WR" else (ctx["D_pm"], ctx["DU_pm"])
        _, tu, tp = pro.tarjan_2sat_closure(q, DU <= tau, (D <= tau) | ~off)
        return tu, tp
    if arm == "CDIOC":
        tin, tout = ctx["cd"]
        s = ctx["u0"]
        U = np.stack([(s - tin) <= tau, (tout - s) <= tau], axis=1)
        return box_struct(U)
    raise KeyError(arm)


def region_context(tb, r, q, eps=None):
    ctx = {"q": q, "u0": tb.u0[r], "rg": regret_table(tb.u0[r])}
    for tag, B in (("wr", tb.B_wr), ("pm", tb.B_pm)):
        if B is not None:
            Q = B[r].max()
            ctx[f"D_{tag}"] = Q - B[r]
            ctx[f"DU_{tag}"] = Q - unary_bound_table(B[r])
    if eps is not None and tb.t_in is not None:
        ctx["cd"] = (tb.t_in[eps][r], tb.t_out[eps][r])
    return ctx


_G = {}


def _eval_chunk(args):
    lo, hi = args
    pro, b, tb, specs, nc_pairs = _G["pro"], _G["b"], _G["tb"], _G["specs"], _G["nc"]
    q = b.q
    unit_by_region = _G["unit_by_region"]
    cand_by_region = _G["cand_by_region"]
    res = {k: {"vol": [], "exact": [], "empty": [], "gap": [], "clauses": [], "region": [],
               "unit_idx": [], "unit_cov": [], "cand_idx": [], "cand_a": [], "cand_b": [], "cand_u": [],
               "nc_elig": [], "nc_cert": [], "t_struct": 0.0, "t_count": 0.0} for k in specs}
    supp = tb.support
    for r in range(lo, hi):
        units = unit_by_region.get(r, np.zeros(0, int))
        cands = cand_by_region.get(r, np.zeros(0, int))
        V = b.unit_vec[units]
        Ca, Cb = (b.cand_a[cands], b.cand_b[cands]) if len(cands) else (np.zeros((0, q), np.int8),) * 2
        Cu = np.maximum(Ca, Cb)
        ctx_cache = {}
        for key, (arm, mode, eps, tau) in specs.items():
            if arm == "LP_RESTRICTED" and not np.isfinite(tau):
                # infinite-threshold convention: every vector has score <= +inf, so the calibrated set is the whole space {0,1}^q
                rr = res[key]
                rr["vol"].append(float(q)); rr["exact"].append(True); rr["empty"].append(False)
                rr["gap"].append(np.nan); rr["clauses"].append(np.nan); rr["region"].append(r)
                rr["unit_idx"] += units.tolist(); rr["unit_cov"] += [True] * len(units)
                if len(cands):
                    rr["cand_idx"] += cands.tolist(); rr["cand_a"] += [True] * len(cands)
                    rr["cand_b"] += [True] * len(cands); rr["cand_u"] += [True] * len(cands)
                continue
            if arm == "LP_RESTRICTED":
                sup_s = regret_table(tb.u0[r])[np.arange(q)[None, :], supp.astype(int)].sum(1)
                inset = {row.tobytes() for row in supp[sup_s <= tau].astype(np.int8)}
                n_in = len(inset)
                f = lambda M: np.array([row.astype(np.int8).tobytes() in inset for row in M], dtype=bool)
                rr = res[key]
                rr["vol"].append(math.log2(n_in) if n_in > 0 else 0.0); rr["exact"].append(True); rr["empty"].append(n_in == 0)
                rr["gap"].append(np.nan); rr["clauses"].append(np.nan); rr["region"].append(r)
                rr["unit_idx"] += units.tolist(); rr["unit_cov"] += f(V).tolist()
                if len(cands):
                    rr["cand_idx"] += cands.tolist(); rr["cand_a"] += f(Ca).tolist(); rr["cand_b"] += f(Cb).tolist(); rr["cand_u"] += f(Cu).tolist()
                continue
            ce = eps if arm == "CDIOC" else None
            if ce not in ctx_cache:
                ctx_cache[ce] = region_context(tb, r, q, ce)
            t0 = time.perf_counter()
            tu, tp = build_struct(pro, arm, ctx_cache[ce], tau)
            t1 = time.perf_counter()
            if arm.startswith("BOX") or arm == "CDIOC":
                emp = bool((~tu.any(1)).any())
                vol, ex = (0.0 if emp else float((tu[:, 0] & tu[:, 1]).sum())), True
            else:
                v, ex, emp = count_log2_volume_flagged(pro, q, tu, tp)
                vol = 0.0 if (emp or not np.isfinite(v)) else max(v, 0.0)
            t2 = time.perf_counter()
            gapv = np.where(tu[:, 0] & tu[:, 1])[0]
            if len(gapv) >= 2:
                sub = tp[np.ix_(gapv, gapv)]
                iu = np.triu_indices(len(gapv), 1)
                ncl = int(np.sum(4 - sub[iu[0], iu[1]].sum(axis=(1, 2))))
            else:
                ncl = 0
            rr = res[key]
            rr["vol"].append(vol); rr["exact"].append(bool(ex)); rr["empty"].append(bool(emp)); rr["gap"].append(len(gapv))
            rr["clauses"].append(ncl); rr["region"].append(r); rr["t_struct"] += t1 - t0; rr["t_count"] += t2 - t1
            rr["unit_idx"] += units.tolist(); rr["unit_cov"] += members(V, tu, tp).tolist()
            if len(cands):
                rr["cand_idx"] += cands.tolist(); rr["cand_a"] += members(Ca, tu, tp).tolist()
                rr["cand_b"] += members(Cb, tu, tp).tolist(); rr["cand_u"] += members(Cu, tu, tp).tolist()
            if nc_pairs is not None and len(nc_pairs):
                j, k = nc_pairs[:, 0], nc_pairs[:, 1]
                el = tu[j, 1] & tu[k, 1]
                rr["nc_elig"].append(int(el.sum())); rr["nc_cert"].append(int((el & ~tp[j, k, 1, 1]).sum()))
    return res


def evaluate_sets(pro, b, tb, specs, n_workers=1, nc_pairs=None):
    """specs: key -> (arm, mode, eps, tau). Returns per-key region and unit level arrays."""
    ubr = defaultdict(list)
    for u, r in enumerate(b.unit_region):
        ubr[int(r)].append(u)
    cbr = defaultdict(list)
    if b.cand_region is not None:
        for k, r in enumerate(b.cand_region):
            cbr[int(r)].append(k)
    _G.update(pro=pro, b=b, tb=tb, specs=specs, nc=nc_pairs,
              unit_by_region={k: np.asarray(v) for k, v in ubr.items()}, cand_by_region={k: np.asarray(v) for k, v in cbr.items()})
    R = len(b.region_cluster)
    n_workers = max(1, int(n_workers))
    chunk = max(1, math.ceil(R / (n_workers * 4)))
    tasks = [(lo, min(R, lo + chunk)) for lo in range(0, R, chunk)]
    if n_workers == 1 or R < 64 or "fork" not in mp.get_all_start_methods():
        parts = [_eval_chunk(t) for t in tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(_eval_chunk, tasks))
    out = {}
    for key in specs:
        agg = defaultdict(list)
        tsum = {"t_struct": 0.0, "t_count": 0.0}
        for p in parts:
            for f, v in p[key].items():
                if f.startswith("t_"):
                    tsum[f] += v
                else:
                    agg[f] += v
        o = {f: np.asarray(v) for f, v in agg.items()}
        order = np.argsort(o["region"], kind="stable")
        for f in ("vol", "exact", "empty", "gap", "clauses", "region"):
            o[f] = o[f][order]
        uo = np.argsort(o["unit_idx"], kind="stable")
        o["unit_idx"], o["unit_cov"] = o["unit_idx"][uo], o["unit_cov"][uo]
        if len(o.get("cand_idx", [])):
            co = np.argsort(o["cand_idx"], kind="stable")
            for f in ("cand_idx", "cand_a", "cand_b", "cand_u"):
                o[f] = o[f][co]
        o.update(tsum)
        out[key] = o
    return out


def cluster_level(b, ev):
    """Cluster-weighted coverage and size per cluster for one evaluated key."""
    C = b.n_clusters
    uc = b.unit_cluster()[ev["unit_idx"]]
    cov = np.bincount(uc, weights=ev["unit_cov"].astype(float), minlength=C) / np.maximum(np.bincount(uc, minlength=C), 1)
    rc = b.region_cluster[ev["region"]]
    nr = np.maximum(np.bincount(rc, minlength=C), 1)
    vol = np.bincount(rc, weights=ev["vol"], minlength=C) / nr
    gap = np.bincount(rc, weights=np.nan_to_num(ev["gap"].astype(float)), minlength=C) / nr
    cls = np.bincount(rc, weights=np.nan_to_num(ev["clauses"].astype(float)), minlength=C) / nr
    return {"coverage": cov, "log2_size": vol, "gap": gap, "clauses": cls}


def group_index(b):
    g = b.cluster_group
    ug, inv = np.unique(g, return_inverse=True)
    return inv, len(ug)


def boot_mean(b, vals, B, seed, extra=None):
    """Bootstrap of the cluster mean with groups as resampling units. Returns (mean, lo, hi, p_two_sided)."""
    inv, G = group_index(b)
    gs = np.bincount(inv, weights=vals, minlength=G)
    gn = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    stats = np.empty(B)
    for lo in range(0, B, 500):
        hi = min(B, lo + 500)
        idx = rng.integers(0, G, size=(hi - lo, G))
        stats[lo:hi] = gs[idx].sum(1) / gn[idx].sum(1)
    m = float(vals.mean())
    p = min(1.0, 2 * min((np.sum(stats <= 0) + 1) / (B + 1), (np.sum(stats >= 0) + 1) / (B + 1)))
    return {"mean": m, "ci95": [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))], "p_boot": float(p), "B": B}


def boot_ratio(b, num_c, den_c, B, seed):
    inv, G = group_index(b)
    gn_ = np.bincount(inv, weights=num_c, minlength=G)
    gd_ = np.bincount(inv, weights=den_c, minlength=G)
    rng = np.random.default_rng(seed)
    st = []
    for lo in range(0, B, 500):
        idx = rng.integers(0, G, size=(min(B, lo + 500) - lo, G))
        d = gd_[idx].sum(1)
        st.append(np.where(d > 0, gn_[idx].sum(1) / np.maximum(d, 1e-12), np.nan))
    st = np.concatenate(st)
    tot = den_c.sum()
    return {"rate": float(num_c.sum() / tot) if tot > 0 else None, "numerator": float(num_c.sum()), "denominator": float(tot),
            "ci95": [float(np.nanpercentile(st, 2.5)), float(np.nanpercentile(st, 97.5))] if tot > 0 else None}


def holm(pvals):
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def chimera_rates(b, evs, family):
    """Conditional rate per arm (own denominator) and a common-denominator rate whose candidate set is
    the pairs covered by every arm in `family` (membership-calibrated arms except LP_RESTRICTED)."""
    if b.cand_region is None or len(b.cand_region) == 0:
        return {}
    both = {k: evs[k]["cand_a"] & evs[k]["cand_b"] for k in evs if len(evs[k].get("cand_idx", []))}
    fam = [k for k in family if k in both and not k.startswith("LP_RESTRICTED")]
    if not both:
        return {}
    common = np.logical_and.reduce([both[k] for k in fam]) if fam else np.zeros(len(b.cand_region), dtype=bool)
    cc = b.region_cluster[b.cand_region]
    out = {}
    for k in both:
        rej = both[k] & ~evs[k]["cand_u"]
        out[k] = {"cond_num": np.bincount(cc, weights=rej, minlength=b.n_clusters), "cond_den": np.bincount(cc, weights=both[k], minlength=b.n_clusters),
                  "common_num": np.bincount(cc, weights=rej & common, minlength=b.n_clusters), "common_den": np.bincount(cc, weights=common, minlength=b.n_clusters)}
    return out


def summarize(b, evs, family, B, seed, contrasts=(), with_ci=True):
    cl = {k: cluster_level(b, evs[k]) for k in evs}
    summ = {}
    chim = chimera_rates(b, evs, family)
    for k, ev in evs.items():
        s = {"coverage_cluster_weighted": float(cl[k]["coverage"].mean()),
             "coverage_unit_weighted": float(ev["unit_cov"].mean()),
             "mean_log2_size": float(cl[k]["log2_size"].mean()),
             "mean_gap": float(np.nanmean(cl[k]["gap"])), "mean_gap_2clauses": float(np.nanmean(cl[k]["clauses"])),
             "share_regions_size_upper_bound": float(1 - ev["exact"].mean()),
             "share_regions_empty": float(ev["empty"].mean()),
             "n_clusters": b.n_clusters, "n_regions": int(len(ev["region"])), "n_units": int(len(ev["unit_idx"])),
             "seconds_struct": ev["t_struct"], "seconds_count": ev["t_count"]}
        if with_ci:
            s["coverage_ci95"] = boot_mean(b, cl[k]["coverage"], B, seed)["ci95"]
            s["log2_size_ci95"] = boot_mean(b, cl[k]["log2_size"], B, seed)["ci95"]
        if k in chim:
            c = chim[k]
            s["chimera_conditional"] = boot_ratio(b, c["cond_num"], c["cond_den"], B, seed) if with_ci else {"rate": float(c["cond_num"].sum() / max(c["cond_den"].sum(), 1)), "denominator": float(c["cond_den"].sum())}
            s["chimera_common_denominator"] = boot_ratio(b, c["common_num"], c["common_den"], B, seed) if with_ci else {"rate": float(c["common_num"].sum() / max(c["common_den"].sum(), 1)), "denominator": float(c["common_den"].sum())}
        if len(ev.get("nc_elig", [])):
            el, ce = np.asarray(ev["nc_elig"]), np.asarray(ev["nc_cert"])
            s["never_cooccurring_pairs"] = {"eligible": int(el.sum()), "certified": int(ce.sum()), "rate": float(ce.sum() / el.sum()) if el.sum() else None,
                                           "regions_with_eligible": int((el > 0).sum())}
        summ[k] = s
    con = {}
    for a, c in contrasts:
        if a in cl and c in cl:
            d = cl[a]["log2_size"] - cl[c]["log2_size"]
            r = boot_mean(b, d, B, seed)
            r["geometric_mean_size_ratio"] = float(2 ** r["mean"])
            r["coverage_difference"] = float(cl[a]["coverage"].mean() - cl[c]["coverage"].mean())
            con[f"{a} - {c}"] = r
    return summ, con


def exact_max_qpbo(c, W, node_limit=2_000_000):
    """max_y c.y + sum_{u<v} W_uv y_u y_v over {0,1}^n (W symmetric, zero diagonal). Returns (value, ok)."""
    n = len(c)
    if n == 0:
        return 0.0, True
    nodes = [0]

    def rec(c, W, base):
        nodes[0] += 1
        if nodes[0] > node_limit:
            raise RuntimeError("node_limit")
        c, W = c.copy(), W.copy()
        free = np.ones(len(c), dtype=bool)
        changed = True
        while changed and free.any():
            changed = False
            Wf = W[:, free]
            up = c + np.maximum(Wf, 0).sum(1)
            lo = c + np.minimum(Wf, 0).sum(1)
            for i in np.where(free)[0]:
                if up[i] <= 0:          # weak persistency: y_i = 0 in some optimum
                    free[i] = False; changed = True
                    break
                if lo[i] >= 0:          # weak persistency: y_i = 1 in some optimum
                    free[i] = False; base += c[i]; c = c + W[:, i]; changed = True
                    break
        idx = np.where(free)[0]
        if len(idx) == 0:
            return base
        cs, Ws = c[idx], W[np.ix_(idx, idx)]
        m = len(idx)
        if m <= 16:
            Y = ((np.arange(1 << m)[:, None] >> np.arange(m)[None, :]) & 1).astype(np.float64)
            return base + float((Y @ cs + 0.5 * np.einsum("ni,ij,nj->n", Y, Ws, Y)).max())
        i = int(np.argmax(np.abs(cs) + np.abs(Ws).sum(1)))
        keep = np.ones(m, dtype=bool); keep[i] = False
        v0 = rec(cs[keep], Ws[np.ix_(keep, keep)], base)
        v1 = rec(cs[keep] + Ws[keep, i], Ws[np.ix_(keep, keep)], base + cs[i])
        return max(v0, v1)

    try:
        return float(rec(np.asarray(c, float), np.asarray(W, float), 0.0)), True
    except RuntimeError:
        return float("nan"), False


def exact_clamped_maxima(u, W):
    q = len(u)
    M = np.full((q, q, 2, 2), -np.inf)
    ok_all = True
    for j in range(q):
        for k in range(j + 1, q):
            rest = np.array([l for l in range(q) if l not in (j, k)])
            for bj in (0, 1):
                for bk in (0, 1):
                    c = u[rest] + W[j, rest] * bj + W[k, rest] * bk
                    val, ok = exact_max_qpbo(c, W[np.ix_(rest, rest)])
                    ok_all &= ok
                    M[j, k, bj, bk] = M[k, j, bk, bj] = val + u[j] * bj + u[k] * bk + W[j, k] * bj * bk
    return M, ok_all


def lp_roof_bound(c, W):
    """LP relaxation of max c.y + sum_{u<v} W_uv y_u y_v (standard linearization); scipy HiGHS."""
    from scipy.optimize import linprog
    n = len(c)
    J, K = np.triu_indices(n, 1)
    nz = np.where(W[J, K] != 0)[0]
    J, K, w = J[nz], K[nz], W[J[nz], K[nz]]
    nv = n + len(J)
    obj = -np.concatenate([c, w])
    rows, rhs = [], []
    for t, (a, bb) in enumerate(zip(J, K)):
        z = n + t
        r1 = np.zeros(nv); r1[z] = 1; r1[a] = -1; rows.append(r1); rhs.append(0)
        r2 = np.zeros(nv); r2[z] = 1; r2[bb] = -1; rows.append(r2); rhs.append(0)
        r3 = np.zeros(nv); r3[z] = -1; r3[a] = 1; r3[bb] = 1; rows.append(r3); rhs.append(1)
    res = linprog(obj, A_ub=np.asarray(rows) if rows else None, b_ub=np.asarray(rhs) if rows else None, bounds=[(0, 1)] * nv, method="highs")
    return float(-res.fun)


def _goe_bundle(name, X, ids, ratings_list, groups):
    uv, ur, cr, ca, cb = [], [], [], [], []
    for i, y in enumerate(ratings_list):
        y = y.astype(np.int8)
        for row in y:
            uv.append(row); ur.append(i)
        obs = {tuple(r) for r in y}
        for a in range(len(y)):
            for c in range(a + 1, len(y)):
                if not np.array_equal(y[a], y[c]):
                    un = np.maximum(y[a], y[c])
                    if tuple(un) not in obs:
                        cr.append(i); ca.append(y[a]); cb.append(y[c])
    ug = {g: k for k, g in enumerate(sorted(set(groups)))}
    q = ratings_list[0].shape[1]
    return Bundle(name, np.asarray(X, dtype=np.float64), np.arange(len(ids)), np.asarray(uv, np.int8), np.asarray(ur),
                  np.asarray([ug[g] for g in groups]), np.asarray(cr, int), np.asarray(ca, np.int8).reshape(-1, q),
                  np.asarray(cb, np.int8).reshape(-1, q), list(ids))


def _red_bundle(name, d):
    X, rc, uv, ur, cr, ca, cb = [], [], [], [], [], [], []
    r0 = 0
    for c, (xm, ym, ypm) in enumerate(zip(d["X_docs"], d["Y_docs"], d["Y_perm_docs"])):
        y = ym.astype(np.int8)
        K = y.shape[1] // 2
        obs = {tuple(v) for v in y}
        for m in range(len(y)):
            X.append(xm[m]); rc.append(c); uv.append(y[m]); ur.append(r0 + m)
            sw = np.concatenate([y[m][K:], y[m][:K]])
            ch = np.maximum(y[m], sw)
            if not np.array_equal(ch, y[m]):
                cr.append(r0 + m); ca.append(y[m]); cb.append(sw)
            for m2 in range(m + 1, len(y)):
                if not np.array_equal(y[m], y[m2]) and tuple(np.maximum(y[m], y[m2])) not in obs:
                    cr.append(r0 + m); ca.append(y[m]); cb.append(y[m2])
        r0 += len(y)
    q = len(uv[0])
    b = Bundle(name, np.asarray(X), np.asarray(rc), np.asarray(uv, np.int8), np.asarray(ur), np.arange(len(d["Y_docs"])),
               np.asarray(cr, int), np.asarray(ca, np.int8).reshape(-1, q), np.asarray(cb, np.int8).reshape(-1, q), list(d["doc_ids"]))
    b.extra["perm_vecs"] = np.vstack(d["Y_perm_docs"]).astype(np.int8)
    return b


def fit_m0_track(pro, goe, track, tr, epochs, goe_m0_wd):
    if track.startswith("GoE"):
        m, _ = goe.fit_marginal_m0(tr["fit"].X, tr["fit"].extra["vote_shares"], tr["tune"].X, tr["tune"].extra["vote_shares"],
                                   tr["fit"].q, SEED_MODEL, goe_m0_wd, epochs=epochs)
        return m
    Xf, Yf = bundle_docs(tr["fit"])
    Xt, Yt = bundle_docs(tr["tune"])
    m, _ = pro.fit_m0_pairs(Xf, Yf, Xt, Yt, tr["fit"].q, SEED_MODEL, 1e-4, epochs=epochs)
    return m


def tune_rule(pro, tr, m0, epochs, n_workers, ck, track, family):
    """Select (pwd, gamma) for the anchored model by mean log2 size on tune-half B after calibrating
    RD|mem on tune-half A at eps = 0.10. Ties: smaller gamma, then larger pwd."""
    tune = tr["tune"]
    inv, G = group_index(tune)
    rng = np.random.default_rng(SEED_TUNEHALF)
    gperm = rng.permutation(G)
    A_groups = set(gperm[: G // 2].tolist())
    A = [c for c in range(tune.n_clusters) if inv[c] in A_groups]
    Bc = [c for c in range(tune.n_clusters) if inv[c] not in A_groups]
    tA, tB = subset_bundle(tune, A), subset_bundle(tune, Bc)
    Yfit = tr["fit"].extra["perm_vecs"] if family == "PERM" else None
    Ytune = tune.extra["perm_vecs"] if family == "PERM" else None
    grid = []
    for pwd in PWD_GRID:
        for cap in GAMMA_GRID:
            key = f"tune/{track}/{family}/pwd={pwd}/cap={cap}"
            rec = ck.get(key)
            if rec is None:
                mdl = fit_wr(pro, tr["fit"], tune, tune.q, SEED_MODEL, pwd, cap, m0, epochs, Yfit, Ytune)
                tabsA = Tables(m0_logits(m0, tA.X))
                _, _, tabsA.B_wr = rd_bounds(pro, mdl, tA.X, n_workers)
                tabsA.S_wr = _scores_true(mdl, tA)
                tau = calibrate(pro, tA, unit_scores(tA, tabsA, arms_mem=()), "RD_WR|mem", PRIMARY_EPS)
                tabsB = Tables(m0_logits(m0, tB.X))
                _, _, tabsB.B_wr = rd_bounds(pro, mdl, tB.X, n_workers)
                ev = evaluate_sets(pro, tB, tabsB, {"k": ("RD_WR", "mem", PRIMARY_EPS, tau)}, n_workers)["k"]
                cl = cluster_level(tB, ev)
                rec = ck.put(key, {"pwd": pwd, "cap": cap, "tau_A": tau, "tuneB_mean_log2_size": float(cl["log2_size"].mean()),
                                   "tuneB_coverage": float(cl["coverage"].mean())})
                tlog(f"  tune rule {track} {family} pwd={pwd} cap={cap}: tune-B size {rec['tuneB_mean_log2_size']:.3f} bits")
            grid.append(rec)
    best = sorted(grid, key=lambda r: (round(r["tuneB_mean_log2_size"], 9), r["cap"], -r["pwd"]))[0]
    return best, grid


def _scores_true(model, b):
    u, W = model.predict_potentials(b.X[b.unit_region].astype(np.float64))
    y = b.unit_vec.astype(np.float64)
    return np.sum(y * u, 1) + 0.5 * np.einsum("bi,bij,bj->b", y, W, y)


def build_tables(pro, b, m0, wr, pm, cdioc, support, n_workers):
    tb = Tables(m0_logits(m0, b.X))
    if wr is not None:
        _, _, tb.B_wr = rd_bounds(pro, wr, b.X, n_workers)
        tb.S_wr = _scores_true(wr, b)
    if pm is not None:
        _, _, tb.B_pm = rd_bounds(pro, pm, b.X, n_workers)
        tb.S_pm = _scores_true(pm, b)
    if cdioc is not None:
        tb.t_in, tb.t_out = {}, {}
        for e, cd in cdioc.items():
            tb.t_in[e], tb.t_out[e] = cdioc_thresholds(cd, b.X)
    tb.support = support
    return tb


def all_specs(pro, cal_b, scores, eps_list=EPS_GRID, mem_arms=MEM_ARMS, score_arms=SCORE_ARMS):
    specs, taus = {}, {}
    for e in eps_list:
        for a in score_arms:
            if f"{a}|score" in scores:
                t = calibrate(pro, cal_b, scores, f"{a}|score", e)
                specs[f"{a}|score@{e:.2f}"] = (a, "score", e, t); taus[f"{a}|score@{e:.2f}"] = t
        for a in mem_arms:
            k = score_key(f"{a}|mem", e)
            if k in scores:
                t = calibrate(pro, cal_b, scores, f"{a}|mem", e)
                specs[f"{a}|mem@{e:.2f}"] = (a, "mem", e, t); taus[f"{a}|mem@{e:.2f}"] = t
    return specs, taus


def per_eps_summary(b, evs, eps, B, seed, nc_pairs=None, with_ci=True):
    sub = {k.split("@")[0]: v for k, v in evs.items() if k.endswith(f"@{eps:.2f}")}
    family = [k for k in sub if k.endswith("|mem")]
    con = list(PRIMARY_CONTRASTS) + [("BOX_M0|score", "2CNF_M0|score"), ("BOX_WR|score", "RD_WR|score"),
                                     ("2CNF_M0|score", "RD_WR|score"), ("RD_PERM|score", "RD_WR|score"),
                                     ("BOX_WR|mem", "RD_WR|mem"), ("LP_RESTRICTED|mem", "RD_WR|mem"),
                                     ("BOX_M0|mem", "2CNF_M0|mem")]
    return summarize(b, sub, family, B, seed, contrasts=con, with_ci=with_ci)


def consistency_check(b, scores, specs, evs):
    """Membership computed from the closed structure must equal r <= tau for every unit (both modes)."""
    bad = {}
    for k, (arm, mode, eps, tau) in specs.items():
        r = scores[score_key(f"{arm}|mem", eps)]
        ev = evs[k]
        mism = int(np.sum(ev["unit_cov"] != (r[ev["unit_idx"]] <= tau)))
        if mism:
            bad[k] = mism
    return bad


def synthetic_bundle(rng, name, n_clusters, q, d, W_true, A, kind="rater"):
    X, rc, uv, ur, cr, ca, cb = [], [], [], [], [], [], []
    r = 0
    for c in range(n_clusters):
        n_reg = 1 if kind == "rater" else rng.integers(2, 6)
        for _ in range(n_reg):
            x = rng.normal(size=d)
            u = x @ A
            n_vec = rng.integers(2, 5) if kind == "rater" else 1
            vecs = []
            for _ in range(n_vec):
                y = (rng.random(q) < 1 / (1 + np.exp(-u))).astype(np.int8)
                for _ in range(2):  # two Gibbs sweeps with true couplings
                    for j in range(q):
                        y[j] = rng.random() < 1 / (1 + np.exp(-(u[j] + W_true[j] @ y - W_true[j, j] * y[j])))
                if y.sum() == 0:
                    y[rng.integers(q)] = 1
                vecs.append(y.astype(np.int8))
            X.append(x); rc.append(c)
            for v in vecs:
                uv.append(v); ur.append(r)
            obs = {tuple(v) for v in vecs}
            for a in range(len(vecs)):
                for bb in range(a + 1, len(vecs)):
                    un = np.maximum(vecs[a], vecs[bb])
                    if not np.array_equal(vecs[a], vecs[bb]) and tuple(un) not in obs:
                        cr.append(r); ca.append(vecs[a]); cb.append(vecs[bb])
            r += 1
    b = Bundle(name, np.asarray(X), np.asarray(rc), np.asarray(uv, np.int8), np.asarray(ur), np.arange(n_clusters) // 2,
               np.asarray(cr, int), np.asarray(ca, np.int8).reshape(-1, q), np.asarray(cb, np.int8).reshape(-1, q), [str(i) for i in range(n_clusters)])
    b.extra["perm_vecs"] = b.unit_vec[np.random.default_rng(1).permutation(len(b.unit_vec))]
    b.extra["vote_shares"] = np.vstack([b.unit_vec[b.unit_region == i].mean(0) for i in range(len(rc))])
    return b


def stage_selftest(work, pro):
    rng = np.random.default_rng(0)
    report = {}
    # 1. clamped bound soundness and r <= s on random instances (q = 6, enumeration)
    q = 6
    Yall = np.array(list(itertools.product((0, 1), repeat=q)), dtype=int)
    viol, rs_viol = 0, 0
    for _ in range(200):
        u = rng.normal(size=q)
        W = np.triu(rng.normal(scale=0.8, size=(q, q)), 1); W = W + W.T
        B = pro.compute_all_clamped_roof_dual_bounds(u, W)
        S = Yall @ u + 0.5 * np.einsum("ni,ij,nj->n", Yall, W, Yall)
        Q = B.max()
        J, K = np.triu_indices(q, 1)
        minpair = B[J[None, :], K[None, :], Yall[:, J], Yall[:, K]].min(1)
        viol += int(np.sum(minpair < S - 1e-9))
        rs_viol += int(np.sum((Q - minpair) > (Q - S) + 1e-9))
    report["bound_soundness_violations"] = viol
    report["r_le_s_violations"] = rs_viol
    # 2. instrumented counter equals the original counter and enumeration
    mism, enum_mism = 0, 0
    for _ in range(300):
        qq = int(rng.integers(4, 12))
        tu = rng.random((qq, 2)) < 0.9
        tp = rng.random((qq, qq, 2, 2)) < 0.85
        tp = tp & np.transpose(tp, (1, 0, 3, 2))
        tp[np.arange(qq), np.arange(qq)] = True
        _, tu2, tp2 = pro.tarjan_2sat_closure(qq, tu, tp)
        a = pro.count_2cnf_log2_volume(qq, tu2, tp2)
        b_, ex, emp = count_log2_volume_flagged(pro, qq, tu2, tp2)
        if not ((np.isinf(a) and np.isinf(b_)) or abs(a - b_) < 1e-12):
            mism += 1
        Yq = np.array(list(itertools.product((0, 1), repeat=qq)), dtype=int)
        n = int(members(Yq, tu2, tp2).sum())
        if ex and not emp and abs((2 ** b_) - n) > 1e-6:
            enum_mism += 1
    report["counter_vs_original_mismatches"] = mism
    report["counter_vs_enumeration_mismatches"] = enum_mism
    # 3. exact clamped maxima vs brute force (q = 9)
    ex_err = 0.0
    for _ in range(20):
        qq = 9
        u = rng.normal(size=qq) - 0.5
        W = np.triu(rng.normal(scale=0.7, size=(qq, qq)), 1); W = W + W.T
        M, ok = exact_clamped_maxima(u, W)
        Yq = np.array(list(itertools.product((0, 1), repeat=qq)), dtype=float)
        S = Yq @ u + 0.5 * np.einsum("ni,ij,nj->n", Yq, W, Yq)
        for j in range(qq):
            for k in range(j + 1, qq):
                for bj in (0, 1):
                    for bk in (0, 1):
                        ex_err = max(ex_err, abs(M[j, k, bj, bk] - S[(Yq[:, j] == bj) & (Yq[:, k] == bk)].max()))
        B = pro.compute_all_clamped_roof_dual_bounds(u, W)
        assert np.all(B[np.isfinite(B)] >= M[np.isfinite(B)] - 1e-9)
    report["exact_clamped_max_abs_error"] = ex_err
    # 4. end-to-end synthetic domain: train, calibrate (both modes), evaluate, consistency, bootstrap
    q, d = 8, 12
    A = rng.normal(scale=0.8, size=(d, q)) - 0.3
    W_true = np.zeros((q, q)); W_true[0, 1] = W_true[1, 0] = -4.0; W_true[2, 3] = W_true[3, 2] = 2.0
    sp = {s: synthetic_bundle(rng, f"syn:{s}", n, q, d, W_true, A) for s, n in (("fit", 400), ("tune", 120), ("cal", 200), ("assess", 200))}
    Xf, Yf = bundle_docs(sp["fit"]); Xt, Yt = bundle_docs(sp["tune"])
    m0, _ = pro.fit_m0_pairs(Xf, Yf, Xt, Yt, q, 11, 1e-4, epochs=6)
    wr = fit_wr(pro, sp["fit"], sp["tune"], q, 11, 5e-4, 0.15, m0, 6)
    pm = fit_wr(pro, sp["fit"], sp["tune"], q, 11, 5e-4, 0.15, m0, 6, sp["fit"].extra["perm_vecs"], sp["tune"].extra["perm_vecs"])
    wj = fit_wr_joint(pro, sp["fit"], sp["tune"], q, 11, 5e-4, 0.15, m0, 6)
    cd = {e: fit_cdioc(sp["tune"], m0_logits(m0, sp["tune"].X), e, 11) for e in EPS_GRID}
    support = np.unique(np.vstack([sp["fit"].unit_vec, sp["tune"].unit_vec]), axis=0)
    tcal = build_tables(pro, sp["cal"], m0, wr, pm, cd, support, 1)
    tass = build_tables(pro, sp["assess"], m0, wr, pm, cd, support, 1)
    sc_cal = unit_scores(sp["cal"], tcal)
    sc_ass = unit_scores(sp["assess"], tass)
    specs, taus = all_specs(pro, sp["cal"], sc_cal)
    evs = evaluate_sets(pro, sp["assess"], tass, specs, n_workers=2)
    report["membership_consistency_mismatches"] = consistency_check(sp["assess"], sc_ass, specs, evs)
    report["tau_mem_le_tau_score_RD_WR"] = all(taus[f"RD_WR|mem@{e:.2f}"] <= taus[f"RD_WR|score@{e:.2f}"] + 1e-12 for e in EPS_GRID)
    # LP_RESTRICTED at an infinite threshold is the whole space (infinite-threshold convention); one finite and one infinite threshold
    lp_specs = {"lp_fin": ("LP_RESTRICTED", "mem", PRIMARY_EPS, taus[f"LP_RESTRICTED|mem@{PRIMARY_EPS:.2f}"]),
                "lp_inf": ("LP_RESTRICTED", "mem", PRIMARY_EPS, float("inf"))}
    ev_lp = evaluate_sets(pro, sp["assess"], tass, lp_specs, n_workers=1)
    report["lp_restricted_checks"] = {"consistency_mismatches": consistency_check(sp["assess"], sc_ass, lp_specs, ev_lp),
                                      "inf_threshold_full_space": bool(np.all(ev_lp["lp_inf"]["unit_cov"]) and np.allclose(ev_lp["lp_inf"]["vol"], q))}
    summ, con = per_eps_summary(sp["assess"], evs, PRIMARY_EPS, 300, 1)
    report["summary_eps010"] = {k: {kk: summ[k][kk] for kk in ("coverage_cluster_weighted", "mean_log2_size")} for k in summ}
    report["contrasts_eps010"] = {k: [round(v["mean"], 4)] + [round(x, 4) for x in v["ci95"]] for k, v in con.items()}
    # 5. E4 repartitions on synthetic pooled clusters
    pool = concat_bundles([sp["cal"], sp["assess"]], "pool")
    tpool = build_tables(pro, pool, m0, wr, pm, cd, support, 1)
    e4 = stage_e4_core(pro, pool, unit_scores(pool, tpool), n_cal_groups=group_index(sp["cal"])[1], R=50)
    report["e4_example"] = e4["RD_WR|mem"]["eps_0.10"]
    # 6. joint model differs from anchored model only in unary training
    report["joint_unary_changed"] = bool(not np.allclose(wj.W_u, m0.W_u))
    report["anchored_unary_unchanged"] = bool(np.allclose(wr.W_u, m0.W_u))
    ok = (report["bound_soundness_violations"] == 0 and report["r_le_s_violations"] == 0 and report["counter_vs_original_mismatches"] == 0
          and report["counter_vs_enumeration_mismatches"] == 0 and report["exact_clamped_max_abs_error"] < 1e-9
          and not report["membership_consistency_mismatches"] and report["tau_mem_le_tau_score_RD_WR"]
          and not report["lp_restricted_checks"]["consistency_mismatches"] and report["lp_restricted_checks"]["inf_threshold_full_space"]
          and report["anchored_unary_unchanged"] and report["joint_unary_changed"])
    report["PASS"] = bool(ok)
    write_json(Path(work) / "selftest_report.json", report)
    tlog("SELFTEST " + ("PASS" if ok else "FAIL") + " " + canonical({k: v for k, v in report.items() if k not in ("summary_eps010", "contrasts_eps010")}))
    return report


def stage_e4_core(pro, pool, scores, n_cal_groups, R=E4_R, seed=SEED_E4):
    inv, G = group_index(pool)
    cl_units = pool.cluster_unit_lists()
    rng = np.random.default_rng(seed)
    parts = [rng.permutation(G) for _ in range(R)]
    out = {}
    keys = sorted({k.split("@")[0] for k in scores})
    for k in keys:
        out[k] = {}
        for e in EPS_GRID:
            sk = score_key(k, e)
            if sk not in scores:
                continue
            s = scores[sk]
            rk = score_key(k.replace("|score", "|mem"), e)
            r = scores[rk] if rk in scores else s
            covs = []
            for perm in parts:
                cal_g = np.zeros(G, dtype=bool); cal_g[perm[:n_cal_groups]] = True
                cal_c = np.where(cal_g[inv])[0]; te_c = np.where(~cal_g[inv])[0]
                tau = float(pro.calibrate_cluster_quantile([s[cl_units[c]] for c in cal_c], e))
                covs.append(float(np.mean([np.mean(r[cl_units[c]] <= tau) for c in te_c])))
            covs = np.asarray(covs)
            out[k][f"eps_{e:.2f}"] = {"mean": float(covs.mean()), "p05": float(np.percentile(covs, 5)), "p95": float(np.percentile(covs, 95)),
                                      "share_below_nominal": float(np.mean(covs < 1 - e)), "R": int(len(covs))}
    return out


def cdioc_hash(cd):
    return sha_bytes(canonical({e: [c["q_in"].W1, c["q_in"].b1, c["q_in"].w2, c["q_in"].b2, c["q_out"].W1, c["q_out"].b1, c["q_out"].w2, c["q_out"].b2] for e, c in cd.items()}).encode())


def _load_dev_models(pro, tdir, rec, track):
    """Load a track's saved development models and check them against the hashes recorded when they were fitted."""
    m0, wr, pm = load_model(pro, tdir / "m0.npz", "m0"), load_model(pro, tdir / "wr.npz", "wr"), load_model(pro, tdir / "perm.npz", "wr")
    cd = _load_cdioc(tdir / "cdioc.npz")
    support = np.load(tdir / "support.npy")
    got = {"m0": model_param_hash(m0), "wr": model_param_hash(wr), "perm": model_param_hash(pm), "cdioc": cdioc_hash(cd), "support": sha_file(tdir / "support.npy")}
    bad = [k for k in got if got[k] != rec[k]]
    if bad:
        raise RuntimeError(f"Saved development models of {track} differ from the hashes recorded when they were fitted ({bad}). "
                           "Set aside checkpoints/dev and models and rerun the development stage from the start.")
    return m0, wr, pm, cd, support, (got["m0"], got["wr"], got["perm"], got["cdioc"])


def _save_cdioc(path, cd):
    arrs = {}
    for e, c in cd.items():
        for side in ("q_in", "q_out"):
            m = c[side]
            for k in ("W1", "b1", "w2"):
                arrs[f"{e:.2f}_{side}_{k}"] = np.asarray(getattr(m, k))
            arrs[f"{e:.2f}_{side}_b2"] = np.asarray([m.b2])
    np.savez(path, **arrs)


def _load_cdioc(path):
    z = np.load(path)
    cd = {}
    for e in EPS_GRID:
        cd[e] = {}
        for side in ("q_in", "q_out"):
            m = QuantileMLP(z[f"{e:.2f}_{side}_W1"].shape[0], 0)
            m.W1, m.b1, m.w2, m.b2 = z[f"{e:.2f}_{side}_W1"], z[f"{e:.2f}_{side}_b1"], z[f"{e:.2f}_{side}_w2"], float(z[f"{e:.2f}_{side}_b2"][0])
            cd[e][side] = m
    return cd


def _flatten_evs(evs):
    flat = {}
    for k, ev in evs.items():
        for f, v in ev.items():
            if isinstance(v, np.ndarray):
                flat[f"{k}::{f}"] = v
            else:
                flat[f"{k}::{f}"] = np.asarray([v])
    return flat


def _unflatten_evs(flat, specs):
    evs = defaultdict(dict)
    for name, v in flat.items():
        k, f = name.split("::")
        evs[k][f] = float(v[0]) if f.startswith("t_") else v
    return dict(evs)


def e0_instrumentation(tr, evs, track):
    b = tr["assess"]
    out = {"assess_clusters": b.n_clusters, "assess_regions": int(len(b.region_cluster)), "assess_units": int(len(b.unit_vec)),
           "chimera_candidates": int(len(b.cand_region)) if b.cand_region is not None else 0,
           "fallback_share_by_arm": {k: float(1 - v["exact"].mean()) for k, v in evs.items() if k.endswith("@0.10")},
           "empty_share_by_arm": {k: float(v["empty"].mean()) for k, v in evs.items() if k.endswith("@0.10")}}
    if track == "GoE_q28":
        fit = tr["fit"].unit_vec
        lab = ["admiration", "gratitude", "annoyance", "disapproval"]
        names = "admiration amusement anger annoyance approval caring confusion curiosity desire disappointment disapproval disgust embarrassment excitement fear gratitude grief joy love nervousness optimism pride realization relief remorse sadness surprise neutral".split()
        idx = [names.index(z) for z in lab]
        pos = fit[:, [idx[0], idx[1]]].any(1)
        neg = fit[:, [idx[2], idx[3]]].any(1)
        out["m8_fit_rater_vectors"] = int(len(fit))
        out["m8_all_four_assigned"] = int(fit[:, idx].all(1).sum())
        out["m8_positive_and_negative_pair_coassigned"] = int((pos & neg).sum())
        out["m8_share_coassigned_among_vectors_with_either"] = float((pos & neg).sum() / max((pos | neg).sum(), 1))
    return out


def e3_exactness(pro, tr, tass, sc_cal, taus, wr, q, n_workers):
    b = tr["assess"]
    out = {}
    if q <= 14:
        Yq = np.array(list(itertools.product((0, 1), repeat=q)), dtype=np.int8)
        u, W = wr.predict_potentials(b.X.astype(np.float64))
        Yf = Yq.astype(float)
        S_all = u @ Yf.T + 0.5 * np.einsum("bij,ni,nj->bn", W, Yf, Yf)
        Qrd = tass.B_wr.max(axis=(1, 2, 3, 4))
        Sstar = S_all.max(1)
        # oracle exact joint conformal set: s* = S* - S, calibrated on cal
        cal = tr["cal"]
        uc, Wc = wr.predict_potentials(cal.X.astype(np.float64))
        Sc_all = uc @ Yf.T + 0.5 * np.einsum("bij,ni,nj->bn", Wc, Yf, Yf)
        code = (cal.unit_vec.astype(int) * (1 << np.arange(q))).sum(1)
        enc = (Yq.astype(int) * (1 << np.arange(q))).sum(1)
        pos_of = {c: i for i, c in enumerate(enc)}
        s_star_cal = Sc_all.max(1)[cal.unit_region] - Sc_all[cal.unit_region, [pos_of[c] for c in code]]
        for e in EPS_GRID:
            tau_m = taus[f"RD_WR|mem@{e:.2f}"]
            # sizes from enumeration
            in_rd = np.zeros((len(b.X), len(Yq)), dtype=bool)
            for r in range(len(b.X)):
                ctx = region_context(tass, r, q)
                tu, tp = build_struct(pro, "RD_WR", ctx, tau_m)
                in_rd[r] = members(Yq, tu, tp)
            exact_super = (Qrd[:, None] - S_all) <= tau_m
            tstar = float(pro.calibrate_cluster_quantile([s_star_cal[u] for u in cal.cluster_unit_lists()], e))
            oracle = (Sstar[:, None] - S_all) <= tstar
            ucode = (b.unit_vec.astype(int) * (1 << np.arange(q))).sum(1)
            uidx = np.array([pos_of[c] for c in ucode])
            cov_or = oracle[b.unit_region, uidx]
            cl = b.cluster_unit_lists()
            lg = lambda M: np.log2(np.maximum(M.sum(1), 1))
            gap = lg(in_rd) - lg(exact_super)
            out[f"eps_{e:.2f}"] = {"rd_vs_exact_superlevel_mean_bits": float(gap.mean()), "share_regions_zero_gap": float(np.mean(gap == 0)),
                                   "rd_superset_of_exact_superlevel": bool(np.all(in_rd | ~exact_super)),
                                   "oracle_exact_joint_cp": {"tau": tstar, "coverage_cluster_weighted": float(np.mean([cov_or[c].mean() for c in cl])),
                                                             "mean_log2_size": float(np.mean(lg(oracle)))},
                                   "rd_mem_mean_log2_size_enumerated": float(np.mean(lg(in_rd)))}
            # counter validation against enumeration for all 2-CNF arms
        mism = 0
        for r in range(min(len(b.X), 500)):
            ctx = region_context(tass, r, q)
            for arm in ("2CNF_M0", "RD_WR"):
                tu, tp = build_struct(pro, arm, ctx, taus[f"{arm}|mem@0.10"])
                v, ex, emp = count_log2_volume_flagged(pro, q, tu, tp)
                n = int(members(Yq, tu, tp).sum())
                if ex and not emp and abs(2 ** v - n) > 1e-6:
                    mism += 1
        out["counter_vs_enumeration_mismatches"] = mism
    else:
        rng = np.random.default_rng(SEED_E3)
        regs = rng.choice(len(b.X), size=min(E3_N_Q28, len(b.X)), replace=False)
        u, W = wr.predict_potentials(b.X[regs].astype(np.float64))
        slack, missed, total, unresolved, vol_gap = [], 0, 0, 0, []
        tau_m = taus["RD_WR|mem@0.10"]
        for i, r in enumerate(regs):
            M, ok = exact_clamped_maxima(u[i], W[i])
            if not ok:
                unresolved += 1
                continue
            Bv = tass.B_wr[r]
            fin = np.isfinite(Bv)
            slack.append((Bv[fin] - M[fin]))
            Q = Bv.max()
            missed += int(np.sum((M[fin] < Q - tau_m) & (Bv[fin] >= Q - tau_m)))
            total += int(np.sum(Bv[fin] >= Q - tau_m))
            off = ~np.eye(q, dtype=bool)[:, :, None, None]
            DU = Q - unary_bound_table(np.where(np.isfinite(M), M, -np.inf))
            _, tu1, tp1 = pro.tarjan_2sat_closure(q, (Q - unary_bound_table(Bv)) <= tau_m, ((Q - Bv) <= tau_m) | ~off)
            _, tu2, tp2 = pro.tarjan_2sat_closure(q, DU <= tau_m, ((Q - M) <= tau_m) | ~off)
            v1, _, _ = count_log2_volume_flagged(pro, q, tu1, tp1)
            v2, _, _ = count_log2_volume_flagged(pro, q, tu2, tp2)
            vol_gap.append(max(v1, 0) - max(v2, 0))
        sl = np.concatenate(slack) if slack else np.zeros(1)
        out["eps_0.10"] = {"regions": int(len(regs)), "unresolved": unresolved, "slack_quantiles": {p: float(np.percentile(sl, p)) for p in (50, 90, 99)},
                           "share_zero_slack": float(np.mean(sl <= 1e-9)), "missed_clause_share_of_admitted_pairs": float(missed / max(total, 1)),
                           "log2_size_gap_bound_minus_exactpair_mean": float(np.mean(vol_gap)) if vol_gap else None, "tau_mem": tau_m}
    return out


def e5_ablations(pro, tr, m0, wr, sel_wr, sel_pm, grid_wr, ep, n_workers, track):
    q = tr["fit"].q
    res = {}
    joint = fit_wr_joint(pro, tr["fit"], tr["tune"], q, SEED_MODEL, sel_wr["pwd"], sel_wr["cap"], m0, ep)
    pm_matched = fit_wr(pro, tr["fit"], tr["tune"], q, SEED_MODEL, sel_wr["pwd"], sel_wr["cap"], m0, ep, tr["fit"].extra["perm_vecs"], tr["tune"].extra["perm_vecs"])
    variants = {"anchored_selected": wr, "joint_unary_same_pwd_gamma": joint, "perm_matched_to_WR_hyperparameters": pm_matched}
    for cap in GAMMA_GRID:
        if cap != sel_wr["cap"]:
            variants[f"anchored_gamma={cap}"] = fit_wr(pro, tr["fit"], tr["tune"], q, SEED_MODEL, sel_wr["pwd"], cap, m0, ep)
    cl_sizes = {}
    for name, mdl in variants.items():
        tc = build_tables(pro, tr["cal"], m0, mdl, None, None, None, n_workers)
        ta = build_tables(pro, tr["assess"], m0, mdl, None, None, None, n_workers)
        sc = unit_scores(tr["cal"], tc, arms_mem=())
        out = {}
        for mode in ("mem", "score"):
            tau = calibrate(pro, tr["cal"], sc, f"RD_WR|{mode}", PRIMARY_EPS)
            ev = evaluate_sets(pro, tr["assess"], ta, {f"RD_WR|{mode}@0.10": ("RD_WR", mode, PRIMARY_EPS, tau)}, n_workers)
            s, _ = summarize(tr["assess"], {f"RD_WR|{mode}": ev[f"RD_WR|{mode}@0.10"]}, [], B_SECONDARY, SEED_BOOT, with_ci=True)
            out[mode] = dict(s[f"RD_WR|{mode}"], tau=tau)
            cl_sizes[(name, mode)] = cluster_level(tr["assess"], ev[f"RD_WR|{mode}@0.10"])["log2_size"]
        res[name] = out
    res["paired_contrasts_vs_anchored_selected"] = {
        f"{name}|{mode} - anchored_selected|{mode}": boot_mean(tr["assess"], cl_sizes[(name, mode)] - cl_sizes[("anchored_selected", mode)], B_SECONDARY, SEED_BOOT)
        for (name, mode) in cl_sizes if name != "anchored_selected"}
    return res


def sensitivity_runs(pro, goe, tr, m0, sel_wr, sel_pm, ep, n_workers, track, meta):
    """Seeds 23 and 37 (M0, WR, PERM refit) at the selected configuration; eps = 0.10; mem and score."""
    q = tr["fit"].q
    out = {}
    for sd in SEEDS_SENS:
        if track.startswith("GoE"):
            m0s, _ = goe.fit_marginal_m0(tr["fit"].X, tr["fit"].extra["vote_shares"], tr["tune"].X, tr["tune"].extra["vote_shares"], q, sd, meta["goe_m0_wd"], epochs=ep)
        else:
            Xf, Yf = bundle_docs(tr["fit"]); Xt, Yt = bundle_docs(tr["tune"])
            m0s, _ = pro.fit_m0_pairs(Xf, Yf, Xt, Yt, q, sd, 1e-4, epochs=ep)
        wrs = fit_wr(pro, tr["fit"], tr["tune"], q, sd, sel_wr["pwd"], sel_wr["cap"], m0s, ep)
        pms = fit_wr(pro, tr["fit"], tr["tune"], q, sd, sel_pm["pwd"], sel_pm["cap"], m0s, ep, tr["fit"].extra["perm_vecs"], tr["tune"].extra["perm_vecs"])
        tc = build_tables(pro, tr["cal"], m0s, wrs, pms, None, None, n_workers)
        ta = build_tables(pro, tr["assess"], m0s, wrs, pms, None, None, n_workers)
        sc = unit_scores(tr["cal"], tc, arms_mem=())
        specs, _ = all_specs(pro, tr["cal"], sc, eps_list=(PRIMARY_EPS,), mem_arms=("BOX_M0", "2CNF_M0", "RD_WR", "RD_PERM"))
        evs = evaluate_sets(pro, tr["assess"], ta, specs, n_workers)
        s, c = per_eps_summary(tr["assess"], evs, PRIMARY_EPS, 1, SEED_BOOT, with_ci=False)
        out[f"seed_{sd}"] = {"summary": {k: {kk: v[kk] for kk in ("coverage_cluster_weighted", "mean_log2_size")} for k, v in s.items()}}
    return out


def e9_lp(pro, tr, wr, q, n=200):
    b = tr["assess"]
    rng = np.random.default_rng(SEED_E3)
    regs = rng.choice(len(b.X), size=min(n, len(b.X)), replace=False)
    u, W = wr.predict_potentials(b.X[regs].astype(np.float64))
    diffs_lp, diffs_rd = [], []
    for i in range(len(regs)):
        B = pro.compute_all_clamped_roof_dual_bounds(u[i], W[i])
        M, _ = exact_clamped_maxima(u[i], W[i])
        for j in range(q):
            for k in range(j + 1, q):
                rest = np.array([l for l in range(q) if l not in (j, k)])
                for bj in (0, 1):
                    for bk in (0, 1):
                        c = u[i][rest] + W[i][j, rest] * bj + W[i][k, rest] * bk
                        lp = lp_roof_bound(c, W[i][np.ix_(rest, rest)]) + u[i][j] * bj + u[i][k] * bk + W[i][j, k] * bj * bk
                        diffs_lp.append(lp - M[j, k, bj, bk]); diffs_rd.append(B[j, k, bj, bk] - M[j, k, bj, bk])
    dl, dr = np.asarray(diffs_lp), np.asarray(diffs_rd)
    return {"clamps": int(len(dl)), "lp_slack_median": float(np.median(dl)), "clamped_bound_slack_median": float(np.median(dr)),
            "share_clamped_bound_tighter_than_lp": float(np.mean(dr < dl - 1e-9)), "share_lp_tighter": float(np.mean(dl < dr - 1e-9))}


def decision_rules_dev(dev):
    """Development-stage readings of R1, R2, R4 (R3 is adopted a priori: membership calibration is never larger)."""
    out = {"R3": "membership calibration adopted as primary for every arm (Lemma: r <= s implies nested sets at the calibrated thresholds)"}
    r1 = {}
    for t, d in dev["tracks"].items():
        if t.startswith("E6"):
            continue
        c = d["per_eps"]["eps_0.10"]["contrasts"]
        a = c.get("2CNF_M0|mem - RD_WR|mem", {}).get("ci95", [0, 0])
        bx = c.get("BOX_M0|mem - 2CNF_M0|mem", {}).get("ci95", [0, 0])
        r1[t] = bool(a[0] > 0 and bx[0] > 0)   # plan R1: 2CNF_M0 - RD_WR and BOX_M0 - 2CNF_M0, both lower bounds > 0
    out["R1_dev_ordering_by_track"] = r1
    r4 = {}
    for t, d in dev["tracks"].items():
        e3 = d.get("E3", {})
        if "eps_0.10" in e3 and "rd_vs_exact_superlevel_mean_bits" in e3["eps_0.10"]:
            r4[t] = {"small": bool(e3["eps_0.10"]["rd_vs_exact_superlevel_mean_bits"] <= 0.10 and e3["eps_0.10"]["share_regions_zero_gap"] >= 0.90)}
        elif "eps_0.10" in e3:
            r4[t] = {"small": bool(e3["eps_0.10"]["missed_clause_share_of_admitted_pairs"] <= 0.05)}
    out["R4_by_track"] = r4
    return out

