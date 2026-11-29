"""Tree-structured comparator, cluster calibration and logical evaluation.
Extracted from the frozen research implementation. See docs/SOURCE_PROVENANCE.md.
"""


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

