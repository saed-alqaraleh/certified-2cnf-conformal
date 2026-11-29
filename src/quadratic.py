"""Quadratic score models, certified bounds, implication closure, counting and calibration.
Extracted from the frozen research implementation. See docs/SOURCE_PROVENANCE.md.
"""


import concurrent.futures as cf


import csv


import hashlib


import itertools


import json


import math


import multiprocessing as mp


import os


import platform


import random


import shutil


import sys


import time


import unicodedata


import urllib.request


from collections import Counter, defaultdict


from datetime import datetime, timezone


from pathlib import Path


import numpy as np


UP_URL = "https://raw.githubusercontent.com/tonytan48/Re-DocRED/ccfb54f5ddf5836027c87badda10f6dfc56efaac/data/"


UP_TRAIN_SHA = "c40a137a1c57f3e2daaf5ebf511eaa1518f9305ffaa3052d46271921a91826f2"


UP_DEV_SHA = "051ee1d057204a5d08ef5502beacdadf191245b5eaf0e29ec2c607cf002c016f"


LARK_FORCE_FINGERPRINT = "502d4a584b1a7deae02e845d9a9a7bab5b9e8d2ff2b44cb7a9096b45f42e4fa4"


LOGFILE = None


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def atomic_bytes(p, b):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def write_json(p, x):
    atomic_bytes(p, (json.dumps(x, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf8"))


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def norm_text(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())


def doc_text_fingerprint(doc):
    raw_txt = " ".join(w for sent in doc["sents"] for w in sent)
    return sha_bytes(norm_text(raw_txt).encode("utf8"))


def tlog(msg):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    if LOGFILE is not None:
        with open(LOGFILE, "a", encoding="utf8") as h:
            h.write(line + "\n")


def sigmoid(z):
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def softplus_neg(z):
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))


def bce_with_logits_sum(logits, targets):
    return (softplus_neg(logits) - logits * targets).sum(axis=-1)


def compute_all_clamped_roof_dual_bounds(theta_u, theta_p, n_iter=12):
    """Single-instance reference wrapper around batched 4D tensor Roof-Dual solver."""
    return compute_batch_clamped_roof_dual_bounds(
        theta_u[None, :], theta_p[None, :, :], n_iter=n_iter
    )[0]


def compute_batch_clamped_roof_dual_bounds(theta_u_batch, theta_p_batch, n_iter=12):
    """Fully vectorized 4D tensor Clamped Roof-Dual solver over a batch of B instances simultaneously.
    Inputs:
      theta_u_batch: shape (B, q)
      theta_p_batch: shape (B, q, q)
    Returns:
      bounds: shape (B, q, q, 2, 2) with diagonal (j == k) masked to -inf.
    """
    B, q = theta_u_batch.shape
    triu_mask = np.triu(np.ones((q, q), dtype=bool), 1)[None, :, :]
    upper = np.where(triu_mask, theta_p_batch, 0.0)
    pos_W = np.maximum(upper, 0.0)
    neg_W = np.maximum(-upper, 0.0)

    alpha = np.where(triu_mask, 0.5, 0.0).astype(np.float64)
    for _ in range(n_iter):
        eff_u = theta_u_batch + (alpha * pos_W).sum(axis=2) + ((1.0 - alpha) * pos_W).sum(axis=1)
        diff = eff_u[:, :, None] - eff_u[:, None, :]
        alpha = np.clip(alpha - 0.25 * np.sign(diff), 0.0, 1.0)
        alpha = np.where(triu_mask, alpha, 0.0)

    D_pos = (alpha * pos_W) + np.swapaxes((1.0 - alpha) * pos_W, 1, 2)
    eye_mask = np.eye(q, dtype=bool)
    D_pos[:, eye_mask] = 0.0
    D_pos_T = np.swapaxes(D_pos, 1, 2)

    full_pos_u = theta_u_batch + D_pos.sum(axis=2)  # (B, q)
    # base_eff[b, j, k, l] = full_pos_u[b, l] - D_pos[b, l, j] - D_pos[b, l, k]
    base_eff = full_pos_u[:, None, None, :] - D_pos_T[:, :, None, :] - D_pos_T[:, None, :, :]

    bounds = np.full((B, q, q, 2, 2), -np.inf, dtype=np.float64)
    off_diag = ~eye_mask
    valid_l = (~eye_mask[:, None, :]) & (~eye_mask[None, :, :])  # (q, q, q)
    neg_W_sym = neg_W + np.swapaxes(neg_W, 1, 2)  # (B, q, q)
    arange_q = np.arange(q)[None, None, None, :]
    b_idx3 = np.arange(B)[:, None, None]

    for bj in (0, 1):
        for bk in (0, 1):
            c_jk = theta_u_batch[:, :, None] * bj + theta_u_batch[:, None, :] * bk + theta_p_batch * (bj * bk)
            shift_l = theta_p_batch[:, :, None, :] * bj + theta_p_batch[:, None, :, :] * bk
            eff_l = np.where(valid_l[None, :, :, :], np.maximum(base_eff + shift_l, 0.0), 0.0)

            u_star = np.argmax(eff_l, axis=3)  # (B, q, q)
            u_star_val = np.take_along_axis(eff_l, u_star[:, :, :, None], axis=3)[:, :, :, 0]
            rep_with_star = neg_W_sym[b_idx3, u_star]  # (B, q, q, q)
            potential_save = np.minimum(rep_with_star, eff_l)
            star_mask = arange_q == u_star[:, :, :, None]
            potential_save = np.where(star_mask | (~valid_l[None, :, :, :]), 0.0, potential_save)
            saved = np.minimum(u_star_val, potential_save.sum(axis=3))

            mat = c_jk + eff_l.sum(axis=3) - saved
            bounds[:, :, :, bj, bk] = np.where(off_diag[None, :, :], mat, -np.inf)

    return bounds


def tarjan_2sat_closure(q, unary_allowed, pair_allowed):
    """Bitmask-accelerated 2-SAT transitive implication closure (O(q^2) bitwise operations)."""
    n_nodes = 2 * q
    reach_mask = [1 << u for u in range(n_nodes)]

    for k in range(q):
        if not unary_allowed[k, 0]:
            reach_mask[2 * k] |= 1 << (2 * k + 1)
        if not unary_allowed[k, 1]:
            reach_mask[2 * k + 1] |= 1 << (2 * k)

    for j in range(q):
        for k in range(j + 1, q):
            pa = pair_allowed[j, k]
            if not pa[0, 0]:
                reach_mask[2 * j] |= 1 << (2 * k + 1)
                reach_mask[2 * k] |= 1 << (2 * j + 1)
            if not pa[0, 1]:
                reach_mask[2 * j] |= 1 << (2 * k)
                reach_mask[2 * k + 1] |= 1 << (2 * j + 1)
            if not pa[1, 0]:
                reach_mask[2 * j + 1] |= 1 << (2 * k + 1)
                reach_mask[2 * k] |= 1 << (2 * j)
            if not pa[1, 1]:
                reach_mask[2 * j + 1] |= 1 << (2 * k)
                reach_mask[2 * k + 1] |= 1 << (2 * j)

    # Bitwise Warshall transitive closure over 2q <= 56 literals using Python 64-bit ints
    for mid in range(n_nodes):
        mid_bit = 1 << mid
        mid_reach = reach_mask[mid]
        for src in range(n_nodes):
            if reach_mask[src] & mid_bit:
                reach_mask[src] |= mid_reach

    tight_unary = unary_allowed.copy()
    satisfiable = True
    for k in range(q):
        r0_to_1 = bool(reach_mask[2 * k] & (1 << (2 * k + 1)))
        r1_to_0 = bool(reach_mask[2 * k + 1] & (1 << (2 * k)))
        if r0_to_1 and r1_to_0:
            satisfiable = False
        if r0_to_1:
            tight_unary[k, 0] = False
        if r1_to_0:
            tight_unary[k, 1] = False
        if not (tight_unary[k, 0] or tight_unary[k, 1]):
            satisfiable = False

    tight_pair = pair_allowed.copy()
    for j in range(q):
        for k in range(j + 1, q):
            for bj in (0, 1):
                u_lit = 2 * j + bj
                rm_u = reach_mask[u_lit]
                tu_j = tight_unary[j, bj]
                for bk in (0, 1):
                    if (not tu_j) or (not tight_unary[k, bk]):
                        tight_pair[j, k, bj, bk] = False
                        tight_pair[k, j, bk, bj] = False
                    elif (rm_u & (1 << (2 * k + (1 - bk)))) or (reach_mask[2 * k + bk] & (1 << (2 * j + (1 - bj)))):
                        tight_pair[j, k, bj, bk] = False
                        tight_pair[k, j, bk, bj] = False

    return satisfiable, tight_unary, tight_pair


def clique_and_edge_packing_upper_bound(comp, tight_pair):
    rem = list(comp)
    log2_ub = 0.0
    while len(rem) >= 3:
        mutex_adj = {u: set() for u in rem}
        for i_a, u in enumerate(rem):
            for v in rem[i_a + 1 :]:
                if not tight_pair[u, v, 1, 1]:
                    mutex_adj[u].add(v)
                    mutex_adj[v].add(u)
        seed = max(rem, key=lambda u: len(mutex_adj[u]))
        if len(mutex_adj[seed]) < 2:
            break
        clique = [seed]
        candidates = sorted(mutex_adj[seed], key=lambda u: len(mutex_adj[u]), reverse=True)
        for c in candidates:
            if all(c in mutex_adj[member] for member in clique):
                clique.append(c)
        if len(clique) < 3:
            break
        log2_ub += math.log2(len(clique) + 1)
        clique_set = set(clique)
        rem = [u for u in rem if u not in clique_set]

    edges = []
    for i_a, u in enumerate(rem):
        for v in rem[i_a + 1 :]:
            allowed_cnt = int(np.sum(tight_pair[u, v]))
            if 0 < allowed_cnt < 4:
                edges.append((allowed_cnt, u, v))
            elif allowed_cnt == 0:
                return -np.inf
    edges.sort(key=lambda x: x[0])
    matched = set()
    for allowed_cnt, u, v in edges:
        if u not in matched and v not in matched:
            matched.add(u)
            matched.add(v)
            log2_ub += math.log2(allowed_cnt)
    log2_ub += float(len(rem) - len(matched))
    return float(log2_ub)


def count_2cnf_log2_volume(q, tight_unary, tight_pair, max_dpll_calls=4096):
    for k in range(q):
        if not (tight_unary[k, 0] or tight_unary[k, 1]):
            return -np.inf

    undecided = [k for k in range(q) if tight_unary[k, 0] and tight_unary[k, 1]]
    if not undecided:
        return 0.0

    neighbors = {k: set() for k in undecided}
    for idx_a, j in enumerate(undecided):
        for k in undecided[idx_a + 1 :]:
            if not np.all(tight_pair[j, k]):
                neighbors[j].add(k)
                neighbors[k].add(j)

    visited = set()
    total_log2 = 0.0

    for root in undecided:
        if root in visited:
            continue
        comp = []
        queue = [root]
        visited.add(root)
        while queue:
            curr = queue.pop()
            comp.append(curr)
            for nb in neighbors[curr]:
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        if len(comp) == 1:
            total_log2 += 1.0
            continue

        m = len(comp)
        imp = [[[] for _ in range(2)] for _ in range(m)]
        adj_mask = [0] * m
        for i_a in range(m):
            va = comp[i_a]
            for i_b in range(i_a + 1, m):
                vb = comp[i_b]
                if not np.all(tight_pair[va, vb]):
                    adj_mask[i_a] |= 1 << i_b
                    adj_mask[i_b] |= 1 << i_a
                    for ba in (0, 1):
                        for bb in (0, 1):
                            if not tight_pair[va, vb, ba, bb]:
                                imp[i_a][ba].append((i_b, 1 - bb))
                                imp[i_b][bb].append((i_a, 1 - ba))

        memo = {}
        calls = [0]
        exceeded = [False]

        def solve(rem_mask, val_mask):
            if rem_mask == 0:
                return 1
            calls[0] += 1
            if calls[0] > max_dpll_calls:
                exceeded[0] = True
                return 0

            iso_count = 0
            active_mask = rem_mask
            temp = rem_mask
            best_var = -1
            best_deg = -1
            while temp:
                lsb = temp & -temp
                u = lsb.bit_length() - 1
                temp ^= lsb
                deg = (adj_mask[u] & rem_mask).bit_count()
                if deg == 0:
                    iso_count += 1
                    active_mask ^= lsb
                elif deg > best_deg:
                    best_deg = deg
                    best_var = u
            if active_mask == 0:
                return 1 << iso_count

            assigned_mask = ((1 << m) - 1) ^ active_mask
            key = (active_mask, val_mask & assigned_mask)
            if key in memo:
                return memo[key] << iso_count

            total = 0
            for b in (0, 1):
                a_mask = assigned_mask | (1 << best_var)
                v_mask = (val_mask & ~(1 << best_var)) | (b << best_var)
                stack = [(best_var, b)]
                ok = True
                while stack and ok:
                    u_var, u_val = stack.pop()
                    for nb_var, req_val in imp[u_var][u_val]:
                        bit = 1 << nb_var
                        if a_mask & bit:
                            if ((v_mask >> nb_var) & 1) != req_val:
                                ok = False
                                break
                        else:
                            a_mask |= bit
                            v_mask = (v_mask & ~bit) | (req_val << nb_var)
                            stack.append((nb_var, req_val))
                if ok:
                    new_rem = ((1 << m) - 1) ^ a_mask
                    total += solve(new_rem, v_mask)
                    if exceeded[0]:
                        return 0
            memo[key] = total
            return total << iso_count

        comp_count = solve((1 << m) - 1, 0)
        if exceeded[0]:
            total_log2 += clique_and_edge_packing_upper_bound(comp, tight_pair)
        elif comp_count <= 0:
            return -np.inf
        else:
            total_log2 += math.log2(comp_count)

    return float(total_log2)


def check_2cnf_membership(y_vec, tight_unary, tight_pair):
    q = len(y_vec)
    for k in range(q):
        if not tight_unary[k, int(y_vec[k])]:
            return False
    for j in range(q):
        bj = int(y_vec[j])
        for k in range(j + 1, q):
            if not tight_pair[j, k, bj, int(y_vec[k])]:
                return False
    return True


def calibrate_cluster_quantile(cal_nonconf_list, eps):
    n_cal = len(cal_nonconf_list)
    vals = np.concatenate(cal_nonconf_list)
    weights = np.concatenate([np.full(len(s), 1.0 / len(s)) for s in cal_nonconf_list])
    order = np.argsort(vals, kind="mergesort")
    s_vals = vals[order]
    s_weights = weights[order]
    cum_w = np.cumsum(s_weights)
    rem_w = n_cal - cum_w
    uniq_mask = np.empty(len(s_vals), dtype=bool)
    uniq_mask[:-1] = s_vals[:-1] != s_vals[1:]
    uniq_mask[-1] = True
    valid_idx = np.where(uniq_mask & ((1.0 + rem_w) / (n_cal + 1.0) <= eps))[0]
    if len(valid_idx) > 0:
        return float(s_vals[valid_idx[0]])
    return float("inf")


class MarginalM0PairModel:
    def __init__(self, in_dim, q, seed=11):
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(max(in_dim, 1))
        self.W_u = rng.uniform(-scale, scale, size=(in_dim, q)).astype(np.float64)
        self.b_u = np.zeros(q, dtype=np.float64)

    def predict_logits(self, X):
        return X @ self.W_u + self.b_u[None, :]

    def copy_state(self):
        return (self.W_u.copy(), self.b_u.copy())

    def load_state(self, state):
        self.W_u, self.b_u = state[0].copy(), state[1].copy()


class PairwisePLLPairModel:
    def __init__(self, in_dim, q, seed=11, init_m0=None, pos_cap=0.15):
        self.q = q
        self.n_pairs = q * (q - 1) // 2
        self.u_idx, self.v_idx = np.triu_indices(q, 1)
        self.pos_cap = float(pos_cap)
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(max(in_dim, 1))
        if init_m0 is not None:
            self.W_u = init_m0.W_u.copy()
            self.b_u = init_m0.b_u.copy()
        else:
            self.W_u = rng.uniform(-scale, scale, size=(in_dim, q)).astype(np.float64)
            self.b_u = np.zeros(q, dtype=np.float64)
        self.W_p = np.zeros((in_dim, self.n_pairs), dtype=np.float64)
        self.b_p = np.zeros(self.n_pairs, dtype=np.float64)

    def predict_potentials(self, X, pos_cap_override=None):
        B = len(X)
        cap = self.pos_cap if pos_cap_override is None else float(pos_cap_override)
        u = X @ self.W_u + self.b_u[None, :]
        p_vec = np.minimum(X @ self.W_p + self.b_p[None, :], cap)
        W = np.zeros((B, self.q, self.q), dtype=np.float64)
        W[:, self.u_idx, self.v_idx] = p_vec
        W[:, self.v_idx, self.u_idx] = p_vec
        return u, W

    def copy_state(self):
        return (self.W_u.copy(), self.b_u.copy(), self.W_p.copy(), self.b_p.copy(), self.pos_cap)

    def load_state(self, state):
        self.W_u, self.b_u, self.W_p, self.b_p = [s.copy() for s in state[:4]]
        self.pos_cap = float(state[4])


def flatten_doc_pairs(X_docs, Y_docs):
    x_all = np.vstack(X_docs)
    y_all = np.vstack(Y_docs)
    w_all = np.concatenate([np.full(len(y), 1.0 / len(y), dtype=np.float64) for y in Y_docs])
    return x_all, y_all, w_all


def fit_m0_pairs(X_fit_docs, Y_fit_docs, X_tune_docs, Y_tune_docs, q, seed, wd, epochs=16, batch_size=256, lr=3e-3):
    xf, yf, wf = flatten_doc_pairs(X_fit_docs, Y_fit_docs)
    xt, yt, wt = flatten_doc_pairs(X_tune_docs, Y_tune_docs)

    model = MarginalM0PairModel(xf.shape[1], q, seed=seed)
    p_emp = np.clip((yf * wf[:, None]).sum(axis=0) / wf.sum(), 1e-3, 1.0 - 1e-3)
    model.b_u = np.log(p_emp / (1.0 - p_emp)).astype(np.float64)

    rng = np.random.default_rng(seed)
    m_W, v_W = np.zeros_like(model.W_u), np.zeros_like(model.W_u)
    m_b, v_b = np.zeros_like(model.b_u), np.zeros_like(model.b_u)
    step = 0
    best_loss = float("inf")
    best_state = model.copy_state()

    for _ in range(epochs):
        perm = rng.permutation(len(xf))
        for lo in range(0, len(perm), batch_size):
            idx = perm[lo : lo + batch_size]
            xb, yb, wb = xf[idx], yf[idx], wf[idx]
            w_norm = wb / wb.sum()
            logits = model.predict_logits(xb)
            probs = sigmoid(logits)
            g_logits = (probs - yb) * w_norm[:, None]
            g_W = xb.T @ g_logits
            g_b = g_logits.sum(axis=0)

            step += 1
            m_W = 0.9 * m_W + 0.1 * g_W
            v_W = 0.999 * v_W + 0.001 * (g_W ** 2)
            m_b = 0.9 * m_b + 0.1 * g_b
            v_b = 0.999 * v_b + 0.001 * (g_b ** 2)
            bc1, bc2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
            model.W_u -= lr * ((m_W / bc1) / (np.sqrt(v_W / bc2) + 1e-8) + wd * model.W_u)
            model.b_u -= lr * ((m_b / bc1) / (np.sqrt(v_b / bc2) + 1e-8))

        val_logits = model.predict_logits(xt)
        val_loss = float((bce_with_logits_sum(val_logits, yt) * wt).sum() / wt.sum())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = model.copy_state()

    model.load_state(best_state)
    return model, best_loss


def fit_pairwise_pll_pairs(
    X_fit_docs,
    Y_fit_docs,
    X_tune_docs,
    Y_tune_docs,
    q,
    seed,
    unary_wd,
    pair_wd,
    init_m0=None,
    pos_cap=0.15,
    epochs=14,
    batch_size=256,
    lr=3e-3,
):
    xf, yf, wf = flatten_doc_pairs(X_fit_docs, Y_fit_docs)
    xt, yt, wt = flatten_doc_pairs(X_tune_docs, Y_tune_docs)

    model = PairwisePLLPairModel(xf.shape[1], q, seed=seed, init_m0=init_m0, pos_cap=pos_cap)
    u_fit_all = xf @ model.W_u + model.b_u[None, :]
    u_tune_all = xt @ model.W_u + model.b_u[None, :]

    p_marg = np.clip((yf * wf[:, None]).sum(axis=0) / wf.sum(), 1e-4, 1.0 - 1e-4)
    co_emp = ((yf[:, model.u_idx] * yf[:, model.v_idx]) * wf[:, None]).sum(axis=0) / wf.sum()
    ind_emp = p_marg[model.u_idx] * p_marg[model.v_idx]
    log_lift = np.log((co_emp + 1e-4) / (ind_emp + 1e-4))
    model.b_p = np.minimum(np.clip(log_lift, -2.5, 2.5), model.pos_cap).astype(np.float64)

    rng = np.random.default_rng(seed)
    params = ["W_p", "b_p"]
    m_state = {k: np.zeros_like(getattr(model, k)) for k in params}
    v_state = {k: np.zeros_like(getattr(model, k)) for k in params}
    step = 0

    def fast_tune_loss():
        p_vec_t = np.minimum(xt @ model.W_p + model.b_p[None, :], model.pos_cap)
        W_t = np.zeros((len(xt), q, q), dtype=np.float64)
        W_t[:, model.u_idx, model.v_idx] = p_vec_t
        W_t[:, model.v_idx, model.u_idx] = p_vec_t
        cond_t = u_tune_all + np.einsum("bij,bj->bi", W_t, yt)
        return float((bce_with_logits_sum(cond_t, yt) * wt).sum() / wt.sum())

    best_loss = fast_tune_loss()
    best_state = model.copy_state()

    for _ in range(epochs):
        perm = rng.permutation(len(xf))
        for lo in range(0, len(perm), batch_size):
            idx = perm[lo : lo + batch_size]
            xb, yb, wb = xf[idx], yf[idx], wf[idx]
            ub = u_fit_all[idx]
            w_norm = wb / wb.sum()

            raw_pvec = xb @ model.W_p + model.b_p[None, :]
            active_mask = (raw_pvec <= model.pos_cap).astype(np.float64)
            p_vec = np.minimum(raw_pvec, model.pos_cap)

            W = np.zeros((len(xb), q, q), dtype=np.float64)
            W[:, model.u_idx, model.v_idx] = p_vec
            W[:, model.v_idx, model.u_idx] = p_vec

            cond_logits = ub + np.einsum("bij,bj->bi", W, yb)
            probs = sigmoid(cond_logits)
            g_cond = (probs - yb) * w_norm[:, None]

            g_pvec = (g_cond[:, model.u_idx] * yb[:, model.v_idx] + g_cond[:, model.v_idx] * yb[:, model.u_idx]) * active_mask
            g_Wp = xb.T @ g_pvec
            g_bp = g_pvec.sum(axis=0)

            grads = {"W_p": g_Wp, "b_p": g_bp}
            wds = {"W_p": pair_wd, "b_p": pair_wd * 0.1}
            step += 1
            bc1, bc2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
            for k in params:
                g = grads[k]
                m_state[k] = 0.9 * m_state[k] + 0.1 * g
                v_state[k] = 0.999 * v_state[k] + 0.001 * (g ** 2)
                upd = (m_state[k] / bc1) / (np.sqrt(v_state[k] / bc2) + 1e-8)
                if wds[k] > 0:
                    upd = upd + wds[k] * getattr(model, k)
                setattr(model, k, getattr(model, k) - lr * upd)
            model.b_p = np.minimum(model.b_p, model.pos_cap)

        val_loss = fast_tune_loss()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = model.copy_state()

    model.load_state(best_state)
    return model, best_loss


def _rd_slice_worker(args):
    u_sl, W_sl, batch_sz = args
    n_s, q = u_sl.shape
    out = np.empty((n_s, q, q, 2, 2), dtype=np.float64)
    for lo in range(0, n_s, batch_sz):
        hi = min(n_s, lo + batch_sz)
        out[lo:hi] = compute_batch_clamped_roof_dual_bounds(u_sl[lo:hi], W_sl[lo:hi], n_iter=12)
    return out


def _parallel_roof_dual_all(u_all, W_all, batch_sz=64, n_workers=None):
    N = len(u_all)
    if n_workers is None:
        n_workers = max(1, min(os.cpu_count() or 2, 8))
    if n_workers <= 1 or N <= batch_sz * 2:
        return _rd_slice_worker((u_all, W_all, batch_sz))
    chunk = max(batch_sz, math.ceil(N / n_workers))
    tasks = [(u_all[i : i + chunk], W_all[i : i + chunk], batch_sz) for i in range(0, N, chunk)]
    ctx_mp = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx_mp) as ex:
        parts = list(ex.map(_rd_slice_worker, tasks))
    return np.concatenate(parts, axis=0)


def build_bidirectional_pair_dataset(docs, splits, doc_embs, rel_list, perm_seed=20261021):
    K = len(rel_list)
    q = 2 * K
    rel2slot = {r: k for k, r in enumerate(rel_list)}
    rng = np.random.default_rng(perm_seed)
    out = {}

    for sname, doc_indices in splits.items():
        X_docs, Y_docs, Y_perm_docs, doc_ids_kept = [], [], [], []
        for idx in doc_indices:
            d = docs[idx]
            E = doc_embs[idx]
            pair_labels = defaultdict(lambda: np.zeros(q, dtype=np.float64))
            for lab in d["labels"]:
                r = lab["r"]
                if r not in rel2slot:
                    continue
                h, t = int(lab["h"]), int(lab["t"])
                if h == t:
                    continue
                slot = rel2slot[r]
                if h < t:
                    pair_labels[(h, t)][slot] = 1.0
                else:
                    pair_labels[(t, h)][K + slot] = 1.0

            if len(pair_labels) < 2:
                continue

            x_list, y_list = [], []
            for (u, v) in sorted(pair_labels):
                y_vec = pair_labels[(u, v)]
                if y_vec.sum() == 0:
                    continue
                eu, ev = E[u].astype(np.float64), E[v].astype(np.float64)
                feat = np.concatenate([eu, ev, eu * ev, eu - ev])
                x_list.append(feat)
                y_list.append(y_vec)

            if len(y_list) < 2:
                continue

            x_mat = np.vstack(x_list)
            y_mat = np.vstack(y_list)
            y_perm = np.column_stack([rng.permutation(y_mat[:, k]) for k in range(q)]).astype(np.float64)

            X_docs.append(x_mat)
            Y_docs.append(y_mat)
            Y_perm_docs.append(y_perm)
            doc_ids_kept.append(f"doc_{idx}")

        out[sname] = {
            "doc_ids": doc_ids_kept,
            "X_docs": X_docs,
            "Y_docs": Y_docs,
            "Y_perm_docs": Y_perm_docs,
        }
    return out



def test_math():
    rng = np.random.default_rng(20261021)

    # 1. Verify Batched 4D Roof-Dual Solver matches single-instance solver to < 1e-12
    B_test, q_test = 16, 10
    tu_batch = rng.normal(size=(B_test, q_test))
    tp_batch = rng.normal(scale=0.6, size=(B_test, q_test, q_test))
    for b in range(B_test):
        tp_batch[b] = np.triu(tp_batch[b], 1)
        tp_batch[b] = tp_batch[b] + tp_batch[b].T
    batch_bounds = compute_batch_clamped_roof_dual_bounds(tu_batch, tp_batch, n_iter=12)
    for b in range(B_test):
        single_b = compute_all_clamped_roof_dual_bounds(tu_batch[b], tp_batch[b], n_iter=12)
        finite_mask = np.isfinite(single_b)
        assert np.array_equal(np.isneginf(batch_bounds[b]), np.isneginf(single_b))
        assert np.max(np.abs(batch_bounds[b][finite_mask] - single_b[finite_mask])) < 1e-12

    # 2. Verify Zero-Slack Roof-Dual Upper Bound against exact 2^q enumeration
    q_enum = 8
    all_y = np.asarray(list(itertools.product((0, 1), repeat=q_enum)), dtype=np.float64)
    tu_e = rng.normal(size=(10, q_enum))
    tp_e = rng.normal(scale=0.7, size=(10, q_enum, q_enum))
    for b in range(10):
        tp_e[b] = np.triu(tp_e[b], 1)
        tp_e[b] = tp_e[b] + tp_e[b].T
    rd_e = compute_batch_clamped_roof_dual_bounds(tu_e, tp_e, n_iter=12)
    max_viol = 0.0
    for b in range(10):
        exact_scores = all_y @ tu_e[b] + 0.5 * np.einsum("ni,ij,nj->n", all_y, tp_e[b], all_y)
        for j in range(q_enum):
            for k in range(j + 1, q_enum):
                for bj in (0, 1):
                    for bk in (0, 1):
                        mask = (all_y[:, j] == bj) & (all_y[:, k] == bk)
                        max_viol = max(max_viol, float(exact_scores[mask].max()) - float(rd_e[b, j, k, bj, bk]))
    assert max_viol <= 1e-11

    # 3. Verify Bitmask Warshall 2-SAT Closure & Exact q=28 Mutex Clique Volume
    tu28 = np.ones((28, 2), dtype=bool)
    tp28 = np.ones((28, 28, 2, 2), dtype=bool)
    for j in range(28):
        for k in range(j + 1, 28):
            tp28[j, k, 1, 1] = tp28[k, j, 1, 1] = False
    sat28, tu28_c, tp28_c = tarjan_2sat_closure(28, tu28, tp28)
    assert sat28
    vol28 = count_2cnf_log2_volume(28, tu28_c, tp28_c)
    assert abs((2.0 ** vol28) - 29.0) < 1e-9

    return {
        "batched_4d_roof_dual_equivalence": "PASS",
        "zero_slack_clamped_roof_dual_bound": "PASS",
        "bitmask_2sat_and_exact_q28_volume": "PASS",
    }

