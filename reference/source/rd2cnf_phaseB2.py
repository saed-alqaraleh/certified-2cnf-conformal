#!/usr/bin/env python3
"""RD-2CNF Phase B2: the post hoc analyses registered in RD2CNF_PhaseB2_Addendum_Plan.md (v1.0).

  E12  Re-DocRED calibration under the test annotation protocol (development file).
       E12a uses no test data; E12b applies development-file thresholds to the official test file.
  E13  Tree-structured comparators of Cauchois, Gupta and Duchi (2021): PGM-CQC (Algorithms 2 and 5),
       the same interval calibrated on its own membership score, and the union refinement with m = 2.
  E14  Per-input computation on one machine, one process, one thread.

Every model is a frozen Phase B model, checked against its recorded hash. The Phase B script (v1.0.3) is
imported as a module; its loaders, tables, calibration, evaluation and bootstrap functions are reused
unchanged. All outputs go to WORK_ROOT/phaseB2. Nothing under results/, models/ or checkpoints/ of Phase B
is written. Every finished unit (track x analysis) is checkpointed; re-running the same command resumes.
A completed results file is never overwritten.

Parallelism: Phase B's multi-process table building and set evaluation; a process pool over the
single-edge models of the tree search, over the four quantile networks, and over (arm, eps) cells of the
1,000-partition E12a analysis; vectorized NumPy across regions, units and partitions.

Usage (one command runs everything; the same command resumes after an interruption):
  python rd2cnf_phaseB2.py --config /path/phaseB_config.json --plan-sha256 <SHA-256 of the addendum plan>
Options: --workers N (default: all CPUs)   --stages e12,e13,e14 (default: all three)
"""
import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import platform
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_VERSION = "phaseB2-1.0.0"
PHASEB_SCRIPT_SHA256 = "c578029b3af92a67de4a7e23b55dd3f7ad13666176fc163f5ca38597bde46484"
PHASEB_PLAN_SHA256 = "ac321dc21e2d4629af299aedd9878c37a1d33fb69c33b554725c5cb8a6cedf3e"
FROZEN_CONFIG_SHA256 = "7c356c9d51924907dc0f0efe735f53dfc30e938461b4b61a5054d9135f067bd0"
TEST_RESULTS_SHA256 = "99ee4db8b2f8ec4ee4035eae9eff8ed693b7562419d7a7a17b6fc82c65f4a3a2"

EPS_GRID = (0.05, 0.10, 0.15, 0.20)
PRIMARY_EPS = 0.10
SEED_SPLIT_DEV = 20261201
SEED_BOOT = 20261121
SEED_QUANTILE = 20261202
R_DEV_SPLITS = 1000
B_PRIMARY = 10000
B_SECONDARY = 2000
TIMING_MAX_REGIONS = 1000
TIMING_BATCH = 64
RIDGE = 1e-4
NEG = -1e18                       # finite stand-in for -inf in max-product; keeps every sum NaN-free
MEM_ARMS = ("BOX_M0", "2CNF_M0", "BOX_WR", "RD_WR", "RD_PERM", "CDIOC", "LP_RESTRICTED")
PRIMARY_COMPARATORS = ("BOX_M0", "2CNF_M0", "RD_PERM", "CDIOC")
QUADRATIC = "RD_WR|mem"
PGM_ARMS = ("PGM_IO|score", "PGM_IO|mem", "PGM_UNION|score")
TRACK_ORDER = ("GoE_q6", "GoE_q28", "ReD_q6", "ReD_q28", "E6_emotions", "E6_scene", "E6_yeast", "E6_enron")
NLP_TRACKS = TRACK_ORDER[:4]
RED_TRACKS = ("ReD_q6", "ReD_q28")

LOGFILE = None
_KEEP = []                        # keeps thread limiters of pool workers alive


# =============================================================================================
# Utilities
# =============================================================================================

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    if LOGFILE is not None:
        with open(LOGFILE, "a", encoding="utf8") as h:
            h.write(line + "\n")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class Heartbeat:
    """Logs the start and end of a step, and a line every `every` seconds while it runs."""

    def __init__(self, label, every=60):
        self.label, self.every, self._stop = label, every, threading.Event()

    def __enter__(self):
        self.t0 = time.time()
        log(f"start: {self.label}")

        def beat():
            while not self._stop.wait(self.every):
                log(f"  ... {self.label}: {time.time() - self.t0:.0f} s elapsed")
        self._th = threading.Thread(target=beat, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        log(f"{'done' if exc[0] is None else 'FAILED'}: {self.label} ({time.time() - self.t0:.1f} s)")
        return False


def _worker_init():
    try:
        from threadpoolctl import threadpool_limits
        _KEEP.append(threadpool_limits(1))
    except Exception:
        pass


def process_pool(n_workers):
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    return cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_worker_init)


def pmap(fn, tasks, n_workers):
    """Ordered map over tasks; a fork pool when it pays off, in-process otherwise."""
    tasks = list(tasks)
    if n_workers <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    with process_pool(min(n_workers, len(tasks))) as ex:
        return list(ex.map(fn, tasks))


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# =============================================================================================
# Cluster-weighted conformal risk control, vectorized over many calibration subsets (E12a)
# =============================================================================================

def cluster_quantile_many(scores, unit_cluster, cal_mask_clusters, eps):
    """Thresholds of pro.calibrate_cluster_quantile for many calibration subsets at once.
    scores (U,), unit_cluster (U,), cal_mask_clusters (R, C) bool -> (R,) thresholds (inf when none).
    The condition is evaluated at the end of each run of equal scores, and only runs containing a
    calibration unit are eligible, so ties with units outside the subset are handled exactly."""
    C = cal_mask_clusters.shape[1]
    sizes = np.bincount(unit_cluster, minlength=C).astype(float)
    w_unit = 1.0 / np.maximum(sizes[unit_cluster], 1.0)
    order = np.argsort(scores, kind="mergesort")
    s_sorted, uc_sorted, w_sorted = scores[order], unit_cluster[order], w_unit[order]
    starts = np.r_[0, np.where(s_sorted[1:] != s_sorted[:-1])[0] + 1]
    ends = np.r_[starts[1:] - 1, len(s_sorted) - 1]
    n_cal = cal_mask_clusters.sum(1).astype(float)
    inc = cal_mask_clusters[:, uc_sorted]
    cum = np.cumsum(inc * w_sorted[None, :], axis=1)
    run_has_cal = np.add.reduceat(inc.astype(np.int32), starts, axis=1) > 0
    rem_end = n_cal[:, None] - cum[:, ends]
    ok = ((1.0 + rem_end) / (n_cal[:, None] + 1.0) <= eps) & run_has_cal
    first = np.where(ok.any(1), ok.argmax(1), -1)
    return np.where(first >= 0, s_sorted[ends[np.maximum(first, 0)]], np.inf)


class ClusterCoverage:
    """Within-cluster coverage for many thresholds at once (units sorted by cluster once)."""

    def __init__(self, unit_cluster, n_clusters):
        self.order = np.argsort(unit_cluster, kind="stable")
        sorted_c = unit_cluster[self.order]
        self.starts = np.r_[0, np.where(sorted_c[1:] != sorted_c[:-1])[0] + 1]
        present = sorted_c[self.starts]
        if len(present) != n_clusters or np.any(present != np.arange(n_clusters)):
            raise ValueError("every cluster must contain at least one unit")
        self.sizes = np.bincount(unit_cluster, minlength=n_clusters).astype(float)

    def __call__(self, scores, taus):
        cov = scores[self.order][None, :] <= np.asarray(taus, dtype=float)[:, None]
        return np.add.reduceat(cov, self.starts, axis=1) / self.sizes[None, :]


_E12 = {}


def _e12a_cell(args):
    """One (arm, eps) cell of E12a over all partitions: matched and pool coverage on evaluation halves."""
    key, eps, tau_pool = args
    s, uc, masks, covf = _E12["scores"][key], _E12["uc"], _E12["masks"], _E12["cov"]
    R = len(masks)
    m_dev, m_pool = np.empty(R), np.empty(R)
    cov_pool = covf(s, [tau_pool])[0]
    for lo in range(0, R, 100):
        mk = masks[lo:lo + 100]
        t_dev = cluster_quantile_many(s, uc, mk, eps)
        cov_dev = covf(s, t_dev)
        ev = ~mk
        n_ev = ev.sum(1)
        m_dev[lo:lo + 100] = (cov_dev * ev).sum(1) / n_ev
        m_pool[lo:lo + 100] = (cov_pool[None, :] * ev).sum(1) / n_ev
    return key, eps, m_dev, m_pool, float(cov_pool.mean())


# =============================================================================================
# Tree-structured model of Cauchois et al. (2021), Sec. 3.3.2: exact sum-product and max-product
# =============================================================================================

def unary_tables(S, alpha):
    """phi[..., k, v] for y_k = v in {0, 1} (the paper's -1, +1): alpha_k^T phi_k(y_k, x) with
    phi_k = 1/2((y_k - 1) s_k, (y_k + 1) s_k), i.e. -alpha_k1 s_k for y_k = -1 and alpha_k2 s_k for y_k = +1."""
    phi = np.empty(S.shape + (2,))
    phi[..., 0] = -alpha[:, 0] * S
    phi[..., 1] = alpha[:, 1] * S
    return phi


class Tree:
    """Rooted at label 0; BFS order, parents, children, and the orientation of every edge."""

    def __init__(self, K, edges):
        self.K = int(K)
        self.edges = [tuple(int(v) for v in e) for e in edges]
        nb = defaultdict(list)
        for a, b in self.edges:
            nb[a].append(b)
            nb[b].append(a)
        self.parent = -np.ones(self.K, dtype=int)
        self.order, seen, i = [0], {0}, 0
        while i < len(self.order):
            u = self.order[i]
            i += 1
            for v in sorted(nb[u]):
                if v not in seen:
                    seen.add(v)
                    self.parent[v] = u
                    self.order.append(v)
        if len(self.order) != self.K or len(self.edges) != self.K - 1:
            raise ValueError("edges do not form a spanning tree")
        self.children = [[] for _ in range(self.K)]
        for v in self.order[1:]:
            self.children[self.parent[v]].append(v)
        self.eidx, self.flip = np.zeros(self.K, dtype=int), np.zeros(self.K, dtype=bool)
        pos = {e: i for i, e in enumerate(self.edges)}
        for c in self.order[1:]:
            p = self.parent[c]
            if (c, p) in pos:
                self.eidx[c], self.flip[c] = pos[(c, p)], False
            else:
                self.eidx[c], self.flip[c] = pos[(p, c)], True

    def child_tables(self, beta):
        """T[c][y_c, y_parent] for every non-root node, from edge tables beta (E, 2, 2) indexed [y_a, y_b]."""
        return {c: (beta[self.eidx[c]].T if self.flip[c] else beta[self.eidx[c]]) for c in self.order[1:]}

    def to_json(self):
        return {"K": self.K, "edges": [list(e) for e in self.edges], "root": 0}


def _lse(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def tree_pass(phi, tree, T, mode):
    """Exact two-pass belief propagation, vectorized over the rows of phi (N, K, 2).
    'sum' -> (log Z (N,), node log-marginals (N,K,2), edge log-marginals {c: (N,2,2) [y_c, y_parent]}).
    'max' -> (max score (N,), max-marginals (N,K,2))."""
    N, K, _ = phi.shape
    red = _lse if mode == "sum" else (lambda a, ax: a.max(axis=ax))
    up = np.zeros((K, N, 2))
    inside = np.empty((K, N, 2))
    for c in reversed(tree.order):
        ins = phi[:, c, :].copy()
        for d in tree.children[c]:
            ins += up[d]
        inside[c] = ins
        if tree.parent[c] >= 0:
            up[c] = red(ins[:, :, None] + T[c][None, :, :], 1)
    top = red(inside[tree.order[0]], 1)
    down = np.zeros((K, N, 2))
    outp = {}
    for c in tree.order[1:]:
        p = tree.parent[c]
        o = phi[:, p, :] + down[p]
        for s in tree.children[p]:
            if s != c:
                o = o + up[s]
        outp[c] = o
        down[c] = red(o[:, None, :] + T[c][None, :, :], 2)
    marg = np.transpose(inside + down, (1, 0, 2))
    if mode == "max":
        return top, marg
    node = marg - top[:, None, None]
    edge = {c: inside[c][:, :, None] + T[c][None, :, :] + outp[c][:, None, :] - top[:, None, None] for c in tree.order[1:]}
    return top, node, edge


def tree_score(phi, tree, T, Y):
    """Unnormalized log-probability s(x, y) for rows phi (N,K,2) and labels Y (N,K) in {0,1}."""
    N = len(Y)
    s = phi[np.arange(N)[:, None], np.arange(tree.K)[None, :], Y].sum(1)
    for c in tree.order[1:]:
        s = s + T[c][Y[:, c], Y[:, tree.parent[c]]]
    return s


def _pack(alpha, beta):
    return np.concatenate([np.ravel(alpha), np.ravel(beta)])


def _unpack(theta, K, E):
    alpha = theta[: 2 * K].reshape(K, 2)
    B = theta[2 * K:].reshape(E, 2, 2)
    return alpha, B - B.mean(axis=(1, 2), keepdims=True)


def tree_objective(theta, S, Y, W, tree, ridge=RIDGE):
    """Weighted negative log-likelihood (weights W sum to one) plus ridge, and its analytic gradient."""
    K, E = tree.K, len(tree.edges)
    n = np.arange(len(Y))
    alpha, beta = _unpack(theta, K, E)
    phi = unary_tables(S, alpha)
    T = tree.child_tables(beta)
    logZ, node, edge = tree_pass(phi, tree, T, "sum")
    ll = tree_score(phi, tree, T, Y) - logZ
    onehot = np.stack([Y == 0, Y == 1], axis=-1).astype(float)
    diff = (onehot - np.exp(node)) * W[:, None, None]
    g_alpha = np.stack([-(S * diff[:, :, 0]).sum(0), (S * diff[:, :, 1]).sum(0)], axis=1)
    g_B = np.zeros((E, 2, 2))
    for c in tree.order[1:]:
        obs = np.zeros((len(Y), 2, 2))
        obs[n, Y[:, c], Y[:, tree.parent[c]]] = 1.0
        g = ((obs - np.exp(edge[c])) * W[:, None, None]).sum(0)
        g_B[tree.eidx[c]] += g.T if tree.flip[c] else g
    g_B -= g_B.mean(axis=(1, 2), keepdims=True)            # chain rule through the centering of each table
    return -(W * ll).sum() + 0.5 * ridge * (theta ** 2).sum(), -_pack(g_alpha, g_B) + ridge * theta


def fit_tree_model(S, Y, w, tree, ridge=RIDGE, maxiter=1000):
    """Weighted maximum likelihood of the tree model: exact sum-product, analytic gradients, L-BFGS-B."""
    from scipy.optimize import minimize
    K, E = tree.K, len(tree.edges)
    W = w / w.sum()
    theta0 = _pack(np.full((K, 2), 0.5), np.zeros((E, 2, 2)))
    res = minimize(tree_objective, theta0, args=(S, Y, W, tree, ridge), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "gtol": 1e-7})
    alpha, beta = _unpack(res.x, K, E)
    return {"alpha": alpha, "beta": beta, "objective": float(res.fun), "converged": bool(res.success),
            "iterations": int(res.nit), "message": str(res.message)}


_PG = {}


def _pair_fit_chunk(pairs):
    """Algorithm 5, step 1: single-edge models by maximum likelihood and their in-sample edge weight
    sum_i w_i [log p(y_ik, y_il | x_i) - log p(y_ik | x_i) - log p(y_il | x_i)]."""
    from scipy.optimize import minimize
    S, Y, w = _PG["S"], _PG["Y"], _PG["w"]
    W = w / w.sum()
    n = np.arange(len(Y))
    out = []
    for k, l in pairs:
        s2, y2 = S[:, [k, l]], Y[:, [k, l]]
        cell = 2 * y2[:, 0] + y2[:, 1]
        obs = np.zeros((len(Y), 4))
        obs[n, cell] = 1.0

        def logits(theta):
            a = theta[:4].reshape(2, 2)
            B = theta[4:].reshape(2, 2)
            phi = unary_tables(s2, a)
            return (phi[:, 0, :, None] + phi[:, 1, None, :] + (B - B.mean())[None]).reshape(-1, 4)

        def f(theta):
            Lf = logits(theta)
            lz = _lse(Lf, 1)
            D = ((obs - np.exp(Lf - lz[:, None])) * W[:, None]).reshape(-1, 2, 2)
            d0, d1 = D.sum(2), D.sum(1)
            g_a = np.array([[-(s2[:, 0] * d0[:, 0]).sum(), (s2[:, 0] * d0[:, 1]).sum()],
                            [-(s2[:, 1] * d1[:, 0]).sum(), (s2[:, 1] * d1[:, 1]).sum()]])
            g_B = D.sum(0)
            g_B = g_B - g_B.mean()
            val = -(W * (Lf[n, cell] - lz)).sum() + 0.5 * RIDGE * (theta ** 2).sum()
            return val, -np.concatenate([g_a.ravel(), g_B.ravel()]) + RIDGE * theta

        res = minimize(f, np.r_[np.full(4, 0.5), np.zeros(4)], jac=True, method="L-BFGS-B",
                       options={"maxiter": 500, "gtol": 1e-9})
        Lf = logits(res.x)
        lp = Lf - _lse(Lf, 1)[:, None]
        P = np.exp(lp).reshape(-1, 2, 2)
        pk, pl = P.sum(2), P.sum(1)
        weight = (w * (lp[n, cell] - np.log(pk[n, y2[:, 0]]) - np.log(pl[n, y2[:, 1]]))).sum()
        out.append((int(k), int(l), float(weight), bool(res.success)))
    return out


def max_spanning_tree(K, weights):
    """Kruskal on {(k, l): weight}; ties broken by the pair order."""
    parent = list(range(K))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    edges = []
    for (k, l), _ in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0])):
        rk, rl = find(k), find(l)
        if rk != rl:
            parent[rk] = rl
            edges.append((k, l))
    return edges


def fit_pgm(S, Y, w, n_workers):
    """Algorithm 5: single-edge fits (parallel over pairs), edge weights, maximum spanning tree, joint fit."""
    K = S.shape[1]
    pairs = [(k, l) for k in range(K) for l in range(k + 1, K)]
    _PG.update(S=S, Y=Y, w=w)
    n_chunks = max(1, min(len(pairs), 4 * max(1, n_workers)))
    chunks = [pairs[i::n_chunks] for i in range(n_chunks)]
    res = [r for part in pmap(_pair_fit_chunk, chunks, n_workers if len(pairs) > 8 else 1) for r in part]
    weights = {(k, l): v for k, l, v, _ in res}
    tree = Tree(K, max_spanning_tree(K, weights))
    fit = fit_tree_model(S, Y, w, tree)
    fit["single_edge_fits_converged"] = int(sum(ok for *_, ok in res))
    fit["single_edge_fits"] = len(res)
    return tree, fit, weights


def pgm_tables(u0_regions, tree, fit):
    return unary_tables(u0_regions, fit["alpha"]), tree.child_tables(fit["beta"])


def clamped_max_marginals(phi, tree, T, I, J, a, b):
    """Max-product with labels I[r], J[r] fixed to (a, b) in every row r with I[r] >= 0."""
    ph = phi.copy()
    rows = np.where(I >= 0)[0]
    ph[rows, I[rows], 1 - a] = NEG
    ph[rows, J[rows], 1 - b] = NEG
    return tree_pass(ph, tree, T, "max")


_QF = {}


def _quantile_job(args):
    i_e, eps = args
    m = _QF["cls"](_QF["X"].shape[1], SEED_QUANTILE + i_e).fit(_QF["X"], _QF["y"], _QF["w"], eps)
    return i_e, m


# =============================================================================================
# PGM sets: inner-outer interval and union refinement, in Phase B's per-region evaluation format
# =============================================================================================

def _cluster_weights(b):
    uc = b.unit_cluster()
    return 1.0 / np.bincount(uc, minlength=b.n_clusters)[uc]


def pgm_unit_scores(phi, T, tree, MM, qhat, b):
    """Score-mode S = qhat - s(x, y) and membership-mode r = qhat - min_k M_k(x; y_k) for every unit."""
    reg, Y = b.unit_region, b.unit_vec.astype(int)
    s = tree_score(phi[reg], tree, T, Y)
    mm = MM[reg][np.arange(len(Y))[:, None], np.arange(tree.K)[None, :], Y].min(1)
    return qhat[reg] - s, qhat[reg] - mm


def _nc_fields(proj_one, joint_ok, nc_pairs, empty):
    """Eligible: the set contains vectors with y_j = 1 and vectors with y_k = 1; certified: no vector has both."""
    j, k = nc_pairs[:, 0], nc_pairs[:, 1]
    el = proj_one[:, j] & proj_one[:, k] & ~empty[:, None]
    return el.sum(1).tolist(), (el & ~joint_ok).sum(1).tolist()


def interval_eval(b, MM, thr, nc_pairs=None):
    """Inner-outer interval {y : M_k(x; y_k) >= thr for all k}; closed-form size; memberships."""
    R, K, _ = MM.shape
    allowed = MM >= thr[:, None, None]
    free = allowed.all(2)
    empty = (~allowed.any(2)).any(1)
    vol = np.where(empty, 0.0, free.sum(1).astype(float))

    def mem(V, regs):
        if len(V) == 0:
            return np.zeros(0, dtype=bool)
        return allowed[regs[:, None], np.arange(K)[None, :], V.astype(int)].all(1)
    ev = {"region": np.arange(R), "vol": vol, "exact": np.ones(R, dtype=bool), "empty": empty,
          "gap": np.where(empty, 0, free.sum(1)).astype(float), "clauses": np.zeros(R),
          "unit_idx": np.arange(len(b.unit_region)), "unit_cov": mem(b.unit_vec, b.unit_region)}
    if b.cand_region is not None and len(b.cand_region):
        ev.update(cand_idx=np.arange(len(b.cand_region)), cand_a=mem(b.cand_a, b.cand_region),
                  cand_b=mem(b.cand_b, b.cand_region), cand_u=mem(np.maximum(b.cand_a, b.cand_b), b.cand_region))
    if nc_pairs is not None and len(nc_pairs):
        ev["nc_elig"], ev["nc_cert"] = _nc_fields(allowed[:, :, 1], np.ones((R, len(nc_pairs)), dtype=bool), nc_pairs, empty)
    return ev


def select_refinement_pairs(free, corr):
    """Per region, the free pair with the most negative fit-split correlation (I = J = -1 if < 2 free labels)."""
    R, K = free.shape
    cm = np.where(np.isfinite(corr), corr, 0.0)
    iu, ju = np.triu_indices(K, 1)
    I, J = -np.ones(R, dtype=int), -np.ones(R, dtype=int)
    for lo in range(0, R, 1024):
        f = free[lo:lo + 1024]
        ok = f[:, iu] & f[:, ju]
        best = np.where(ok, cm[iu, ju][None, :], np.inf).argmin(1)
        has = ok.any(1)
        I[lo:lo + 1024] = np.where(has, iu[best], -1)
        J[lo:lo + 1024] = np.where(has, ju[best], -1)
    return I, J


def union_eval(b, phi, T, tree, MM, thr, corr, nc_pairs=None, return_parts=False):
    """Union refinement (Cauchois et al. 2021, Sec. 3.3.2) with m = 2. In every region with at least two
    free labels, the chosen pair is fixed to each of its four assignments; each feasible assignment adds
    the interval of its clamped max-marginals. The four pieces are disjoint, so sizes add exactly."""
    R, K, _ = MM.shape
    allowed0 = MM >= thr[:, None, None]
    I, J = select_refinement_pairs(allowed0.all(2), corr)
    refined = I >= 0
    rect_ok = np.zeros((R, 4), dtype=bool)
    rect_allowed = np.zeros((R, 4, K, 2), dtype=bool)
    for ab, (a, bb) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        top, mmc = clamped_max_marginals(phi, tree, T, I, J, a, bb)
        rect_ok[:, ab] = top >= thr
        rect_allowed[:, ab] = mmc >= thr[:, None, None]
    nr = ~refined
    rect_ok[nr] = False
    rect_ok[nr, 0] = ~(~allowed0[nr].any(2)).any(1)
    rect_allowed[nr] = False
    rect_allowed[nr, 0] = allowed0[nr]
    nfree = rect_allowed.all(3).sum(2)
    tot = np.where(rect_ok, np.exp2(nfree.astype(float)), 0.0).sum(1)
    empty = tot == 0
    vol = np.where(empty, 0.0, np.log2(np.maximum(tot, 1.0)))
    live = rect_ok[:, :, None, None] & rect_allowed
    proj = live.any(1)

    def mem(V, regs):
        if len(V) == 0:
            return np.zeros(0, dtype=bool)
        V = V.astype(int)
        rows = np.arange(len(V))
        Ir, Jr = I[regs], J[regs]
        rect = np.where(Ir >= 0, 2 * V[rows, np.maximum(Ir, 0)] + V[rows, np.maximum(Jr, 0)], 0)
        al = rect_allowed[regs, rect]
        return rect_ok[regs, rect] & al[rows[:, None], np.arange(K)[None, :], V].all(1)
    ev = {"region": np.arange(R), "vol": vol, "exact": np.ones(R, dtype=bool), "empty": empty,
          "gap": np.where(empty, 0, proj.all(2).sum(1)).astype(float), "clauses": np.zeros(R),
          "unit_idx": np.arange(len(b.unit_region)), "unit_cov": mem(b.unit_vec, b.unit_region),
          "refined_share": float(refined.mean())}
    if b.cand_region is not None and len(b.cand_region):
        ev.update(cand_idx=np.arange(len(b.cand_region)), cand_a=mem(b.cand_a, b.cand_region),
                  cand_b=mem(b.cand_b, b.cand_region), cand_u=mem(np.maximum(b.cand_a, b.cand_b), b.cand_region))
    if nc_pairs is not None and len(nc_pairs):
        j, k = nc_pairs[:, 0], nc_pairs[:, 1]
        joint = (live[:, :, j, 1] & live[:, :, k, 1]).any(1)
        ev["nc_elig"], ev["nc_cert"] = _nc_fields(proj[:, :, 1], joint, nc_pairs, empty)
    return (ev, (I, J, rect_ok, rect_allowed)) if return_parts else ev


def joint_chimera(ph, b, ev_arm, ev_quad, B, seed):
    """Chimeric-union rejection over candidates inside both the comparator and the quadratic set."""
    if b.cand_region is None or len(b.cand_region) == 0:
        return None
    joint = ev_arm["cand_a"] & ev_arm["cand_b"] & ev_quad["cand_a"] & ev_quad["cand_b"]
    cc = b.region_cluster[b.cand_region]
    C = b.n_clusters
    den = np.bincount(cc, weights=joint, minlength=C)
    out = {}
    for name, ev in (("comparator", ev_arm), ("quadratic", ev_quad)):
        num = np.bincount(cc, weights=joint & ~ev["cand_u"], minlength=C)
        out[name] = ph.boot_ratio(b, num, den, B, seed)
    return out


# =============================================================================================
# Run context, inputs, reproduction check
# =============================================================================================

class Ctx:
    def __init__(self, cfgB, work, ph, pro, goe, n_workers):
        self.cfgB, self.work, self.ph, self.pro, self.goe = cfgB, Path(work), ph, pro, goe
        self.n_workers = max(1, int(n_workers))
        self.out = self.work / "phaseB2"
        for sub in ("results", "checkpoints", "cache"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)
        self.ck = ph.Checkpoints(self.out / "checkpoints")
        self.frozen = ph.read_json(self.work / "results" / "frozen_config.json")
        self.test_results = ph.read_json(self.work / "results" / "test_results.json")
        self.data = None
        self.dev = None


def check_inputs(ctx, plan_path, plan_sha, strict=True):
    rec = {"addendum_plan_file": str(plan_path), "addendum_plan_sha256": sha_file(plan_path), "artifact_pins_enforced": bool(strict)}
    if rec["addendum_plan_sha256"] != plan_sha:
        raise SystemExit("The addendum plan differs from --plan-sha256: the registered plan changed.")
    pins = {"phaseB_script": (Path(ctx.ph.__file__), PHASEB_SCRIPT_SHA256),
            "frozen_config": (ctx.work / "results" / "frozen_config.json", FROZEN_CONFIG_SHA256),
            "test_results": (ctx.work / "results" / "test_results.json", TEST_RESULTS_SHA256)}
    for name, (p, want) in pins.items():
        rec[f"{name}_sha256"] = sha_file(p)
        if strict and rec[f"{name}_sha256"] != want:
            raise SystemExit(f"{name} ({p}) differs from the frozen Phase B artifact.")
    if strict and ctx.frozen.get("plan_sha256") != PHASEB_PLAN_SHA256:
        raise SystemExit("frozen_config.json does not record the Phase B plan.")
    if ctx.frozen.get("script_sha256") != rec["phaseB_script_sha256"]:
        raise SystemExit("The Phase B script differs from the one that produced frozen_config.json.")
    return rec


def load_data(ctx):
    if ctx.data is None:
        with Heartbeat("rebuilding the confirmatory inputs with the Phase B loaders"):
            tracks, meta = ctx.ph.load_domains(ctx.cfgB, ctx.work, ctx.pro, ctx.goe, include_test=True)
        ctx.data = {"tracks": tracks, "meta": meta}
    return ctx.data


def load_models(ctx, track):
    ph, pro = ctx.ph, ctx.pro
    mdir = ctx.work / "models" / track
    fz = ctx.frozen["tracks"][track]
    m0 = ph.load_model(pro, mdir / "m0.npz", "m0")
    wr = ph.load_model(pro, mdir / "wr.npz", "wr")
    pm = ph.load_model(pro, mdir / "perm.npz", "wr")
    for nm, mdl in (("m0", m0), ("wr", wr), ("perm", pm)):
        if ph.model_param_hash(mdl) != fz[f"{nm}_sha256"]:
            raise SystemExit(f"Model hash mismatch for {track}/{nm}: the frozen model changed.")
    cd = ph._load_cdioc(mdir / "cdioc.npz")
    if "cdioc_sha256" in fz and ph.cdioc_hash(cd) != fz["cdioc_sha256"]:
        raise SystemExit(f"CDioC quantile model hash mismatch for {track}.")
    if "support_sha256" in fz and sha_file(mdir / "support.npy") != fz["support_sha256"]:
        raise SystemExit(f"Observed-support hash mismatch for {track}.")
    support = np.load(mdir / "support.npy")
    nc = np.asarray(fz["nc_pairs"]) if fz.get("nc_pairs") is not None else None
    return {"m0": m0, "wr": wr, "pm": pm, "cd": cd, "support": support, "nc": nc}


def track_tables(ctx, track, tr, M):
    """Calibration pool, thresholds and test tables exactly as in the confirm stage (primary block)."""
    ph, pro = ctx.ph, ctx.pro
    calb = ph.concat_bundles([tr["cal"], tr["assess"]], f"{track}:calpool")
    tcal = ph.build_tables(pro, calb, M["m0"], M["wr"], M["pm"], M["cd"], M["support"], ctx.n_workers)
    specs, taus = ph.all_specs(pro, calb, ph.unit_scores(calb, tcal))
    del tcal
    tb = tr["test"]
    ttab = ph.build_tables(pro, tb, M["m0"], M["wr"], M["pm"], M["cd"], M["support"], ctx.n_workers)
    return calb, specs, taus, tb, ttab, ph.unit_scores(tb, ttab)


def reproduction_check(ctx, track, specs, taus, tb, tscores):
    """Thresholds against test_results.json; unit memberships against the confirmatory checkpoints."""
    ph = ctx.ph
    rec = {"tau_max_abs_diff": 0.0, "tau_infinite_disagreements": 0, "unit_mismatches": {},
           "n_regions": int(len(tb.region_cluster)), "n_units": int(len(tb.unit_vec)), "n_sets_checked": 0}
    stored = ctx.test_results["tracks"][track]["cal+assess|test"]
    for k, t in taus.items():
        arm_mode, e = k.split("@")
        st = stored[f"eps_{e}"]["taus"].get(arm_mode)
        if st is None:
            continue
        if np.isfinite(st) and np.isfinite(t):
            rec["tau_max_abs_diff"] = max(rec["tau_max_abs_diff"], abs(float(st) - float(t)))
        elif np.isfinite(st) != np.isfinite(t):
            rec["tau_infinite_disagreements"] += 1
    cks = ph.Checkpoints(ctx.work / "checkpoints" / "confirm")
    key = f"{track}/cal+assess/test"
    rec["checkpoint_found"] = bool(cks.has(key + "/done") and cks.has(key))
    evs = None
    if rec["checkpoint_found"]:
        evs = ph._unflatten_evs(cks.get(key), specs)
        for k, (arm, mode, e, tau) in specs.items():
            ev = evs.get(k)
            if ev is None:
                rec["unit_mismatches"][k] = "missing"
                continue
            r = np.asarray(tscores[ph.score_key(f"{arm}|mem", e)])
            if len(ev["unit_idx"]) != len(r):
                rec["unit_mismatches"][k] = f"unit count {len(ev['unit_idx'])} vs {len(r)}"
                continue
            rec["n_sets_checked"] += 1
            m = int(np.sum(ev["unit_cov"] != (r[ev["unit_idx"]] <= tau)))
            if m:
                rec["unit_mismatches"][k] = m
    rec["exact"] = bool(rec["checkpoint_found"] and rec["tau_max_abs_diff"] <= 1e-9 and rec["tau_infinite_disagreements"] == 0
                        and not rec["unit_mismatches"])
    return rec, evs


def quadratic_evs(ctx, track, tb, ttab, specs, stored_evs, exact, nc):
    if exact and stored_evs is not None:
        return {k: v for k, v in stored_evs.items() if k.startswith(QUADRATIC + "@")}, "confirmatory checkpoint (exact reproduction)"
    sub = {k: v for k, v in specs.items() if k.startswith(QUADRATIC + "@")}
    with Heartbeat(f"{track}: re-evaluating the quadratic 2-CNF set on the rebuilt test inputs"):
        evs = ctx.ph.evaluate_sets(ctx.pro, tb, ttab, sub, ctx.n_workers, nc)
    return evs, "re-evaluated on the rebuilt test inputs"


# =============================================================================================
# E12: Re-DocRED development file
# =============================================================================================

def redocred_relations(ctx):
    meta = (ctx.data or {}).get("meta", {})
    rels = meta.get("redocred", {}).get("relations") or ctx.test_results.get("data", {}).get("redocred", {}).get("relations")
    if not rels:
        raise SystemExit("Re-DocRED relation lists not found in the run metadata.")
    return rels


def redocred_dev(ctx):
    """Eligible development documents as bundles for both Re-DocRED tracks; entity features cached."""
    if ctx.dev is not None:
        return ctx.dev
    ph, pro = ctx.ph, ctx.pro
    cfg = ph.read_json(ctx.cfgB["PRO_CONFIG_JSON"])
    rw = ctx.work / "redocred"
    devp = rw / "cache" / "raw" / "dev_revised.json"
    dev = json.loads(devp.read_bytes())
    train_docs = pro.load_and_firewall_redocred(rw)
    train_fp = {pro.doc_text_fingerprint(d) for d in train_docs}
    test_fp_raw = set()
    tpath = ctx.work / "redocred_test" / "cache" / "raw" / "test_revised.json"
    if tpath.exists():
        test_fp_raw = {pro.doc_text_fingerprint(d) for d in json.loads(tpath.read_bytes())}
    dev_fp_all = {pro.doc_text_fingerprint(d) for d in dev}
    test_fp_eval = test_fp_raw - train_fp - dev_fp_all         # the documents the test evaluation retained
    fps = [pro.doc_text_fingerprint(d) for d in dev]
    dup_train = [i for i, f in enumerate(fps) if f in train_fp]
    dup_test = [i for i, f in enumerate(fps) if f in test_fp_eval]
    drop = set(dup_train) | set(dup_test)
    kept = [d for i, d in enumerate(dev) if i not in drop]
    elig = [i for i, d in enumerate(kept) if len({tuple(sorted((int(l["h"]), int(l["t"])))) for l in d["labels"] if int(l["h"]) != int(l["t"])}) >= 2]
    rev = ph.read_json(Path(ctx.cfgB["PRO_WORK"]) / "output" / "environment_and_revision.json")["resolved_sha"]
    dsha = sha_file(devp)
    cache = ctx.out / "cache" / "redocred_dev_entity_features.npz"
    cmeta = ctx.out / "cache" / "redocred_dev_entity_features.json"
    want = {"dev_sha256": dsha, "encoder_revision": rev, "eligible": len(elig), "dropped": sorted(drop)}
    embs = None
    if cache.exists() and cmeta.exists() and ph.read_json(cmeta).get("key") == want:
        with np.load(cache) as z:
            embs = {int(k): z[k] for k in z.files}
        log(f"loaded cached development-file entity features ({len(embs)} documents)")
    if embs is None or set(embs) != set(elig):
        with Heartbeat(f"encoding {len(elig)} development documents (archived encoder revision)"):
            embs = ph.encode_redocred_docs(cfg, kept, elig, rev)
        tmp = cache.with_name(cache.stem + ".tmp.npz")
        np.savez(tmp, **{str(k): v for k, v in embs.items()})
        os.replace(tmp, cache)
        ph.write_json(cmeta, {"key": want, "sha256": sha_file(cache)})
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "unknown"
    rels = redocred_relations(ctx)
    out = {"meta": {"dev_documents": len(dev), "dev_sha256": dsha, "duplicates_of_training_documents": len(dup_train),
                    "duplicates_of_evaluated_test_documents": len(dup_test), "eligible_documents": len(elig),
                    "encoder_revision": rev, "encoding_device": device, "tracks": {}}}
    for track in RED_TRACKS:
        dat = ctx.pro.build_bidirectional_pair_dataset(kept, {"dev": elig}, embs, rels[track], perm_seed=cfg["SPLIT_SEED"])
        b = ph._red_bundle(f"{track}:dev", dat["dev"])
        titles = [ph.norm_text(kept[int(str(i).split("_")[-1])].get("title", str(i))) for i in dat["dev"]["doc_ids"]]
        tg = {t: g for g, t in enumerate(sorted(set(titles)))}
        b.extra["title_group"] = np.asarray([tg[t] for t in titles])
        out[track] = b
        out["meta"]["tracks"][track] = {"documents": int(b.n_clusters), "title_groups": len(tg), "entity_pairs": int(len(b.region_cluster))}
    ctx.dev = out
    return out


def _density(b):
    return {"documents": int(b.n_clusters), "entity_pairs_per_document": float(len(b.region_cluster) / b.n_clusters),
            "relation_labels_per_entity_pair": float(b.unit_vec.sum(1).mean())}


def e12_track(ctx, track, M, calb, taus, tb, ttab, tscores):
    ph, pro = ctx.ph, ctx.pro
    db = redocred_dev(ctx)[track]
    with Heartbeat(f"{track}: tables for {db.n_clusters} development documents"):
        dtab = ph.build_tables(pro, db, M["m0"], M["wr"], M["pm"], M["cd"], M["support"], ctx.n_workers)
        dsc = {k: np.asarray(v, dtype=float) for k, v in ph.unit_scores(db, dtab).items()}
    del dtab
    uc, C = db.unit_cluster(), db.n_clusters
    # ---- E12a: random half partitions of title groups --------------------------------------------
    groups = db.extra["title_group"]
    ug = np.unique(groups)
    rng = np.random.default_rng(SEED_SPLIT_DEV)
    masks = np.zeros((R_DEV_SPLITS, C), dtype=bool)
    for r in range(R_DEV_SPLITS):
        masks[r] = np.isin(groups, rng.permutation(ug)[: len(ug) // 2])
    cells = [(ph.score_key(f"{a}|mem", e), e, float(taus[f"{a}|mem@{e:.2f}"])) for a in MEM_ARMS for e in EPS_GRID
             if ph.score_key(f"{a}|mem", e) in dsc and f"{a}|mem@{e:.2f}" in taus]
    _E12.update(scores=dsc, uc=uc, masks=masks, cov=ClusterCoverage(uc, C))
    with Heartbeat(f"{track}: E12a, {len(cells)} cells x {R_DEV_SPLITS} partitions"):
        res = pmap(_e12a_cell, cells, ctx.n_workers)
    summ = lambda v, e: {"mean": float(v.mean()), "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                         "share_below_nominal": float(np.mean(v < 1 - e))}
    e12a = defaultdict(dict)
    for key, e, m_dev, m_pool, whole in res:
        arm = key.split("|")[0]
        e12a[arm][f"eps_{e:.2f}"] = {"matched": summ(m_dev, e), "pool": summ(m_pool, e), "pool_whole_dev_file": whole,
                                     "pool_threshold": float(taus[f"{arm}|mem@{e:.2f}"])}
    q = e12a["RD_WR"]["eps_0.10"]
    rule = {"matched_mean": q["matched"]["mean"], "pool_mean": q["pool"]["mean"],
            "condition_matched_at_least_0.895": bool(q["matched"]["mean"] >= 1 - PRIMARY_EPS - 0.005),
            "condition_pool_below_0.90": bool(q["pool"]["mean"] < 1 - PRIMARY_EPS)}
    rule["supported"] = bool(rule["condition_matched_at_least_0.895"] and rule["condition_pool_below_0.90"])
    # ---- E12b: thresholds from all development documents, applied to the official test file ------
    lists = db.cluster_unit_lists()
    dev_specs = {}
    for a in MEM_ARMS:
        for e in EPS_GRID:
            sk = ph.score_key(f"{a}|mem", e)
            if sk in dsc:
                dev_specs[f"{a}|mem@{e:.2f}"] = (a, "mem", e, float(pro.calibrate_cluster_quantile([dsc[sk][u] for u in lists], e)))
    tuc = tb.unit_cluster()
    cov = {}
    for k, (a, mode, e, t) in dev_specs.items():
        r = np.asarray(tscores[ph.score_key(f"{a}|mem", e)])
        cl = np.bincount(tuc, weights=(r <= t).astype(float), minlength=tb.n_clusters) / np.bincount(tuc, minlength=tb.n_clusters)
        bm = ph.boot_mean(tb, cl, B_SECONDARY, SEED_BOOT)
        cov[k] = {"coverage_cluster_weighted": float(cl.mean()), "coverage_ci95": bm["ci95"], "threshold": t,
                  "pool_threshold": float(taus[k]) if k in taus else None}
    sub = {k: v for k, v in dev_specs.items() if abs(v[2] - PRIMARY_EPS) < 1e-12}
    with Heartbeat(f"{track}: E12b sets at eps = 0.10 with development-file thresholds ({len(sub)} arms)"):
        evs_full = ph.evaluate_sets(pro, tb, ttab, sub, ctx.n_workers, None)
    mism = ph.consistency_check(tb, tscores, sub, evs_full)
    evs = {k.split("@")[0]: v for k, v in evs_full.items()}
    cons = [(f"{a}|mem", QUADRATIC) for a in PRIMARY_COMPARATORS]
    with Heartbeat(f"{track}: E12b paired bootstrap ({B_PRIMARY} resamples)"):
        summ_b, con_b = ph.summarize(tb, evs, [k for k in evs if not k.startswith("LP_RESTRICTED")], B_PRIMARY, SEED_BOOT, contrasts=cons, with_ci=True)
    return {"E12a": dict(e12a), "E12a_reading_rule": rule, "R_partitions": R_DEV_SPLITS,
            "density": {"development_file": _density(db), "calibration_pool": _density(calb), "test_file": _density(tb)},
            "E12b": {"coverage_all_eps": cov, "eps_0.10": {"summary": summ_b, "contrasts": con_b},
                     "membership_consistency_mismatches": mism}}


# =============================================================================================
# E13: PGM-CQC comparators
# =============================================================================================

def e13_track(ctx, track, tr, M, calb, tb, quad_evs):
    ph, pro = ctx.ph, ctx.pro
    m0, nc = M["m0"], M["nc"]
    fit, tune = tr["fit"], tr["tune"]
    Sf = ph.m0_logits(m0, fit.X)[fit.unit_region]
    Yf = fit.unit_vec.astype(int)
    t0 = time.time()
    with Heartbeat(f"{track}: tree search and fit (Algorithm 5; {Sf.shape[1] * (Sf.shape[1] - 1) // 2} single-edge models, {len(Yf)} units)"):
        tree, fitres, weights = fit_pgm(Sf, Yf, _cluster_weights(fit), ctx.n_workers)
    t_fit = time.time() - t0
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(Yf.T.astype(float))

    def tables(b):
        phi, T = pgm_tables(ph.m0_logits(m0, b.X), tree, fitres)
        return phi, T, tree_pass(phi, tree, T, "max")[1]

    phi_t, T_t, _ = tables(tune)
    s_tune = tree_score(phi_t[tune.unit_region], tree, T_t, tune.unit_vec.astype(int))
    _QF.update(cls=ph.QuantileMLP, X=tune.X[tune.unit_region].astype(np.float64), y=s_tune, w=_cluster_weights(tune))
    with Heartbeat(f"{track}: four quantile networks (pinball loss, tune split)"):
        qnets = dict(pmap(_quantile_job, list(enumerate(EPS_GRID)), ctx.n_workers))
    phi_c, T_c, MM_c = tables(calb)
    phi_x, T_x, MM_x = tables(tb)
    lists = calb.cluster_unit_lists()
    out = {"tree": tree.to_json(), "edge_weights_top": sorted(([k, l, v] for (k, l), v in weights.items()), key=lambda r: -r[2])[: tree.K],
           "fit": jsonable({k: v for k, v in fitres.items()}), "seconds_tree_search_and_fit": t_fit,
           "units_fit": int(len(Yf)), "units_tune": int(len(s_tune)), "eps": {}}
    for ie, e in enumerate(EPS_GRID):
        qn = qnets[ie]
        q_c, q_x = qn.predict(calb.X.astype(np.float64)), qn.predict(tb.X.astype(np.float64))
        S_c, r_c = pgm_unit_scores(phi_c, T_c, tree, MM_c, q_c, calb)
        tau_s = float(pro.calibrate_cluster_quantile([S_c[u] for u in lists], e))
        tau_m = float(pro.calibrate_cluster_quantile([r_c[u] for u in lists], e))
        t1 = time.perf_counter()
        ev_s = interval_eval(tb, MM_x, q_x - tau_s, nc)
        t2 = time.perf_counter()
        ev_m = interval_eval(tb, MM_x, q_x - tau_m, nc)
        t3 = time.perf_counter()
        ev_u = union_eval(tb, phi_x, T_x, tree, MM_x, q_x - tau_s, corr, nc)
        t4 = time.perf_counter()
        for ev, dt in ((ev_s, t2 - t1), (ev_m, t3 - t2), (ev_u, t4 - t3)):
            ev["t_struct"], ev["t_count"] = dt, 0.0
        S_x, r_x = pgm_unit_scores(phi_x, T_x, tree, MM_x, q_x, tb)
        tuc = tb.unit_cluster()
        checks = {"mem_mode_membership_mismatches": int(np.sum(ev_m["unit_cov"] != (r_x <= tau_m))),
                  "score_mode_interval_misses_score_set": int(np.sum((S_x <= tau_s) & ~ev_s["unit_cov"])),
                  "union_misses_score_set": int(np.sum((S_x <= tau_s) & ~ev_u["unit_cov"])),
                  "union_outside_interval": int(np.sum(ev_u["unit_cov"] & ~ev_s["unit_cov"])),
                  "score_set_coverage_cluster_weighted": float(np.mean(np.bincount(tuc, weights=(S_x <= tau_s), minlength=tb.n_clusters)
                                                                       / np.bincount(tuc, minlength=tb.n_clusters)))}
        evs = {QUADRATIC: quad_evs[f"{QUADRATIC}@{e:.2f}"], "PGM_IO|score": ev_s, "PGM_IO|mem": ev_m, "PGM_UNION|score": ev_u}
        B = B_PRIMARY if abs(e - PRIMARY_EPS) < 1e-12 else B_SECONDARY
        summ, con = ph.summarize(tb, evs, [QUADRATIC], B, SEED_BOOT, contrasts=[(a, QUADRATIC) for a in PGM_ARMS], with_ci=True)
        for a in PGM_ARMS:
            summ[a].pop("chimera_common_denominator", None)
            summ[a]["mean_gap_2clauses"] = None
            jc = joint_chimera(ph, tb, evs[a], evs[QUADRATIC], B, SEED_BOOT)
            if jc is not None:
                summ[a]["chimera_joint_with_quadratic"] = jc
        summ["PGM_UNION|score"]["share_regions_refined"] = ev_u["refined_share"]
        out["eps"][f"eps_{e:.2f}"] = {"summary": summ, "contrasts": con,
                                      "taus": {"PGM_IO|score": tau_s, "PGM_IO|mem": tau_m, "PGM_UNION|score": tau_s}, "checks": checks}
        log(f"{track}: E13 eps {e:.2f}: mean log2 size PGM_IO|score {summ['PGM_IO|score']['mean_log2_size']:.3f}, "
            f"PGM_UNION|score {summ['PGM_UNION|score']['mean_log2_size']:.3f}, quadratic {summ[QUADRATIC]['mean_log2_size']:.3f}")
    return jsonable(out)


# =============================================================================================
# E14: per-input computation on one machine (one process, one thread)
# =============================================================================================

def e14_track(ctx, track, M, tb, tau, e13_res):
    ph, pro = ctx.ph, ctx.pro
    N = int(min(TIMING_MAX_REGIONS, len(tb.region_cluster)))
    X = tb.X[:N].astype(np.float64)
    q = tb.q
    first_unit = {}
    for k_u, r in enumerate(tb.unit_region):
        if r < N and int(r) not in first_unit:
            first_unit[int(r)] = k_u
    try:
        from threadpoolctl import threadpool_limits
        limiter = threadpool_limits(1)
    except Exception:
        limiter = None
    try:
        a = time.perf_counter(); u0 = ph.m0_logits(M["m0"], X); t_m0 = time.perf_counter() - a
        a = time.perf_counter(); u, W = M["wr"].predict_potentials(X); t_pot = time.perf_counter() - a
        Bw = np.empty((N, q, q, 2, 2))
        a = time.perf_counter()
        for lo in range(0, N, TIMING_BATCH):
            Bw[lo:lo + TIMING_BATCH] = pro.compute_batch_clamped_roof_dual_bounds(u[lo:lo + TIMING_BATCH], W[lo:lo + TIMING_BATCH], n_iter=12)
        t_bound = time.perf_counter() - a
        tabs = ph.Tables(u0, B_wr=Bw)
        tc, tm, tn, tp_ = [], [], [], []
        tree = None
        if e13_res is not None:
            tree = Tree(e13_res["tree"]["K"], e13_res["tree"]["edges"])
            fit = {"alpha": np.asarray(e13_res["fit"]["alpha"]), "beta": np.asarray(e13_res["fit"]["beta"])}
            phi_all, T = pgm_tables(u0, tree, fit)
        for r in range(N):
            a = time.perf_counter()
            rc = ph.region_context(tabs, r, q)
            tu, tpair = ph.build_struct(pro, "RD_WR", rc, tau)
            tc.append(time.perf_counter() - a)
            V = tb.unit_vec[[first_unit.get(r, 0)]]
            a = time.perf_counter(); ph.members(V, tu, tpair); tm.append(time.perf_counter() - a)
            a = time.perf_counter(); ph.count_log2_volume_flagged(pro, q, tu, tpair); tn.append(time.perf_counter() - a)
            if tree is not None:
                a = time.perf_counter(); tree_pass(phi_all[r:r + 1], tree, T, "max"); tp_.append(time.perf_counter() - a)
    finally:
        if limiter is not None:
            limiter.restore_original_limits()
    ms = lambda v: None if not len(v) else {"median_ms": float(np.median(v) * 1e3), "mean_ms": float(np.mean(v) * 1e3)}
    return {"regions": N, "q": int(q), "threads": 1, "processes": 1, "bound_batch": TIMING_BATCH, "cpu_model": cpu_model(),
            "cpu_count": os.cpu_count(),
            "per_input_ms": {"marginal_logits": t_m0 / N * 1e3, "couplings": t_pot / N * 1e3, "clamped_bounds": t_bound / N * 1e3},
            "clause_extraction_and_closure": ms(tc), "membership_test": ms(tm), "exact_counting": ms(tn), "pgm_max_marginals": ms(tp_)}


# =============================================================================================
# Orchestration
# =============================================================================================

def needed_keys(track, stages):
    keys = [f"repro/{track}"]
    if "e13" in stages:
        keys.append(f"E13/{track}")
    if "e12" in stages and track in RED_TRACKS:
        keys.append(f"E12/{track}")
    if "e14" in stages:
        keys.append(f"E14/{track}")
    return keys


def run(ctx, plan_path, plan_sha, stages, strict=True):
    ph = ctx.ph
    final = ctx.out / "results" / "phaseB2_results.json"
    if final.exists():
        raise SystemExit(f"Completed results exist ({final}); they are not overwritten.")
    prov = check_inputs(ctx, plan_path, plan_sha, strict)
    prov.update({"script_version": SCRIPT_VERSION, "script_sha256": sha_file(__file__), "started_utc": now(), "stages": sorted(stages),
                 "cpu_model": cpu_model(), "cpu_count": os.cpu_count(), "workers": ctx.n_workers, "environment": ph.environment_record()})
    lock = ctx.out / "results" / "PHASEB2_LOCK.json"
    if lock.exists():
        prev = ph.read_json(lock)
        if prev["addendum_plan_sha256"] != prov["addendum_plan_sha256"] or prev.get("script_sha256") != prov["script_sha256"]:
            raise SystemExit("An interrupted run with a different plan or script exists; it is not mixed with this one.")
        prov["resumed_from_utc"] = prev["started_utc"]
    else:
        ph.write_json(lock, {"addendum_plan_sha256": prov["addendum_plan_sha256"], "script_sha256": prov["script_sha256"], "started_utc": prov["started_utc"]})
    tracks = [t for t in TRACK_ORDER if t in ctx.frozen["tracks"]]
    results = {"provenance": prov, "reproduction": {}, "E12": {}, "E13": {}, "E14": {}, "not_available": {}}
    for i_t, track in enumerate(tracks):
        keys = needed_keys(track, stages)
        log(f"=== track {track} ({i_t + 1}/{len(tracks)}) ===")
        if not all(ctx.ck.has(k) for k in keys):
            data = load_data(ctx)
            if track not in data["tracks"]:
                results["not_available"][track] = "not built by the Phase B loaders in this run"
                log(f"{track}: not available in this run; skipped")
                continue
            tr = data["tracks"][track]
            M = load_models(ctx, track)
            with Heartbeat(f"{track}: tables for the calibration pool and the test set"):
                calb, specs, taus, tb, ttab, tscores = track_tables(ctx, track, tr, M)
            rec, stored = reproduction_check(ctx, track, specs, taus, tb, tscores)
            ctx.ck.put(f"repro/{track}", jsonable(rec))
            log(f"{track}: reproduction exact = {rec['exact']} (max threshold difference {rec['tau_max_abs_diff']:.2e}; "
                f"sets checked {rec['n_sets_checked']}; disagreeing sets {len(rec['unit_mismatches'])})")
            if "e13" in stages and not ctx.ck.has(f"E13/{track}"):
                qe, source = quadratic_evs(ctx, track, tb, ttab, specs, stored, rec["exact"], M["nc"])
                res = e13_track(ctx, track, tr, M, calb, tb, qe)
                res["pairing_source"] = source
                ctx.ck.put(f"E13/{track}", res)
            if "e12" in stages and track in RED_TRACKS and not ctx.ck.has(f"E12/{track}"):
                ctx.ck.put(f"E12/{track}", jsonable(e12_track(ctx, track, M, calb, taus, tb, ttab, tscores)))
                if not ctx.ck.has("E12/meta"):
                    ctx.ck.put("E12/meta", jsonable(redocred_dev(ctx)["meta"]))
            if "e14" in stages and not ctx.ck.has(f"E14/{track}"):
                with Heartbeat(f"{track}: E14 timing (one thread)"):
                    ctx.ck.put(f"E14/{track}", jsonable(e14_track(ctx, track, M, tb, taus[f"{QUADRATIC}@0.10"],
                                                                     ctx.ck.get(f"E13/{track}") if ctx.ck.has(f"E13/{track}") else None)))
            del calb, specs, taus, tb, ttab, tscores, stored
        else:
            log(f"{track}: all units checkpointed; skipped")
        results["reproduction"][track] = ctx.ck.get(f"repro/{track}")
        for name in ("E13", "E12", "E14"):
            if ctx.ck.has(f"{name}/{track}"):
                results[name][track] = ctx.ck.get(f"{name}/{track}")
        if track in results["E12"]:
            log(f"{track}: E12a reading rule supported = {results['E12'][track]['E12a_reading_rule']['supported']}")
        ph.write_json(ctx.out / "results" / "phaseB2_results.partial.json", results)
    if results["E13"]:
        pv = {f"{t}: {a} - {QUADRATIC}": results["E13"][t]["eps"]["eps_0.10"]["contrasts"][f"{a} - {QUADRATIC}"]["p_boot"]
              for t in NLP_TRACKS if t in results["E13"] for a in PGM_ARMS}
        results["E13_holm"] = {"family": "3 arms x 4 language tracks at eps = 0.10", "pvalues_bootstrap": pv, "holm_adjusted": ph.holm(pv)}
    if results["E12"]:
        pv = {f"{t}: {a}|mem - {QUADRATIC}": results["E12"][t]["E12b"]["eps_0.10"]["contrasts"][f"{a}|mem - {QUADRATIC}"]["p_boot"]
              for t in RED_TRACKS if t in results["E12"] for a in PRIMARY_COMPARATORS}
        results["E12b_holm"] = {"family": "4 primary contrasts x 2 Re-DocRED tracks", "pvalues_bootstrap": pv, "holm_adjusted": ph.holm(pv)}
        if not ctx.ck.has("E12/meta"):
            load_data(ctx)
            ctx.ck.put("E12/meta", jsonable(redocred_dev(ctx)["meta"]))
        results["E12_data"] = ctx.ck.get("E12/meta")
    results["provenance"]["completed_utc"] = now()
    ph.write_json(final, results)
    write_summary_csv(ctx, results)
    log(f"Phase B2 complete: {final}")
    return results


def write_summary_csv(ctx, res):
    f = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    rows = [["analysis", "track", "eps", "arm", "coverage", "coverage_lo", "coverage_hi", "mean_log2_size",
             "delta_log2_size_vs_quadratic", "delta_lo", "delta_hi", "size_ratio_vs_quadratic", "holm_p"]]
    holm = res.get("E13_holm", {}).get("holm_adjusted", {})
    for t, r in res.get("E13", {}).items():
        for ek, blk in r["eps"].items():
            for a, s in blk["summary"].items():
                c = blk["contrasts"].get(f"{a} - {QUADRATIC}", {})
                hp = holm.get(f"{t}: {a} - {QUADRATIC}") if ek == "eps_0.10" else None
                rows.append(["E13", t, ek[4:], a, f(s["coverage_cluster_weighted"]), f(s["coverage_ci95"][0]), f(s["coverage_ci95"][1]),
                             f(s["mean_log2_size"]), f(c.get("mean")), f(c["ci95"][0] if c else None), f(c["ci95"][1] if c else None),
                             f(c.get("geometric_mean_size_ratio")), f(hp)])
    holm = res.get("E12b_holm", {}).get("holm_adjusted", {})
    for t, r in res.get("E12", {}).items():
        for a, d in r["E12a"].items():
            for ek, v in d.items():
                for kind in ("matched", "pool"):
                    rows.append([f"E12a_{kind}", t, ek[4:], a, f(v[kind]["mean"]), f(v[kind]["p05"]), f(v[kind]["p95"]), "", "", "", "", "", ""])
        for k, v in r["E12b"]["coverage_all_eps"].items():
            arm, e = k.split("@")
            s = r["E12b"]["eps_0.10"]["summary"].get(arm) if e == "0.10" else None
            c = r["E12b"]["eps_0.10"]["contrasts"].get(f"{arm} - {QUADRATIC}", {}) if e == "0.10" else {}
            rows.append(["E12b", t, e, arm, f(v["coverage_cluster_weighted"]), f(v["coverage_ci95"][0]), f(v["coverage_ci95"][1]),
                         f(s["mean_log2_size"]) if s else "", f(c.get("mean")), f(c["ci95"][0] if c else None), f(c["ci95"][1] if c else None),
                         f(c.get("geometric_mean_size_ratio")), f(holm.get(f"{t}: {arm} - {QUADRATIC}"))])
    path = ctx.out / "results" / "phaseB2_summary.csv"
    path.write_text("\n".join(",".join(r) for r in rows) + "\n", encoding="utf8")


def load_phaseB(work_root):
    path = Path(work_root) / "rd2cnf_phaseB.py"
    spec = importlib.util.spec_from_file_location("rd2cnf_phaseB", str(path))
    ph = importlib.util.module_from_spec(spec)
    sys.modules["rd2cnf_phaseB"] = ph
    spec.loader.exec_module(ph)
    return ph


def main():
    global LOGFILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="phaseB_config.json of the Phase B run")
    ap.add_argument("--plan-sha256", required=True, help="SHA-256 of RD2CNF_PhaseB2_Addendum_Plan.md")
    ap.add_argument("--plan", default=None, help="path of the addendum plan (default: next to this script)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2, help="worker processes (default: all CPUs)")
    ap.add_argument("--stages", default="e12,e13,e14", help="comma-separated subset of e12,e13,e14")
    ap.add_argument("--allow-unpinned-artifacts", action="store_true", help=argparse.SUPPRESS)   # synthetic tests only
    a = ap.parse_args()
    stages = {s.strip().lower() for s in a.stages.split(",") if s.strip()}
    if not stages <= {"e12", "e13", "e14"}:
        ap.error("--stages must be a subset of e12,e13,e14")
    plan = Path(a.plan) if a.plan else Path(__file__).resolve().parent / "RD2CNF_PhaseB2_Addendum_Plan.md"
    cfgB = json.loads(Path(a.config).read_text(encoding="utf8"))
    work = Path(cfgB["WORK_ROOT"])
    (work / "phaseB2").mkdir(parents=True, exist_ok=True)
    LOGFILE = work / "phaseB2" / "phaseB2.log"
    try:
        import torch  # initialise CUDA before the GoEmotions module hides GPUs from this process (as Phase B does)
        torch.cuda.is_available()
    except Exception:
        pass
    ph = load_phaseB(work)
    ph.LOGFILE = LOGFILE
    pro = ph.load_module(cfgB["PRO_SOURCE"], "rd_pro")
    goe = ph.load_module(cfgB["GOE_SOURCE"], "rd_goe")
    ctx = Ctx(cfgB, work, ph, pro, goe, a.workers)
    log(f"Phase B2 {SCRIPT_VERSION} started: work root {work}; workers {ctx.n_workers}; stages {','.join(sorted(stages))}")
    run(ctx, plan, a.plan_sha256, stages, strict=not a.allow_unpinned_artifacts)


if __name__ == "__main__":
    main()
