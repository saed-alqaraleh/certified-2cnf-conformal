"""Unit tests of the Phase B2 estimators against brute-force enumeration (synthetic data only).
Usage: python -I unit_tests.py PHASEB2_PY PRO_SOURCE_PY
"""
import importlib.util
import itertools
import json
import sys

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


def brute(phi, T, tree, K):
    Y = np.array(list(itertools.product((0, 1), repeat=K)))
    s = np.stack([B2.tree_score(phi[[n]].repeat(len(Y), 0), tree, T, Y) for n in range(len(phi))])   # (N, 2^K)
    return Y, s


def main(b2_path, pro_path):
    global B2
    B2 = load(b2_path, "b2")
    pro = load(pro_path, "rd_pro")
    rng = np.random.default_rng(0)
    rep = {}

    # 1. vectorized cluster-weighted thresholds equal the archived function, with ties and infinite scores
    worst = 0
    for trial in range(40):
        C = rng.integers(5, 40)
        sizes = rng.integers(1, 5, size=C)
        uc = np.repeat(np.arange(C), sizes)
        s = np.round(rng.normal(size=len(uc)), 1)                       # heavy ties
        s[rng.random(len(uc)) < 0.05] = np.inf
        masks = rng.random((25, C)) < 0.5
        masks[:, 0] = True
        for e in (0.05, 0.1, 0.2):
            got = B2.cluster_quantile_many(s, uc, masks, e)
            for r in range(len(masks)):
                lists = [s[uc == c] for c in np.where(masks[r])[0]]
                want = pro.calibrate_cluster_quantile(lists, e)
                if not ((np.isinf(want) and np.isinf(got[r])) or abs(want - got[r]) < 1e-12):
                    worst += 1
    rep["cluster_quantile_many_mismatches"] = worst
    C = 30
    uc = rng.permutation(np.repeat(np.arange(C), rng.integers(1, 6, size=C)))
    s = rng.normal(size=len(uc))
    taus = rng.normal(size=7)
    got = B2.ClusterCoverage(uc, C)(s, taus)
    want = np.array([[np.mean(s[uc == c] <= t) for c in range(C)] for t in taus])
    rep["cluster_coverage_max_abs_error"] = float(np.abs(got - want).max())

    # 2-4. sum-product, max-product and clamped max-product against enumeration on random trees
    errs = {"logZ": 0.0, "node_marg": 0.0, "edge_marg": 0.0, "max": 0.0, "max_marg": 0.0, "clamped": 0.0}
    for trial in range(30):
        K = rng.integers(3, 8)
        parent = [-1] + [int(rng.integers(0, i)) for i in range(1, K)]
        edges = [(i, parent[i]) if rng.random() < 0.5 else (parent[i], i) for i in range(1, K)]
        tree = B2.Tree(K, edges)
        alpha = rng.normal(size=(K, 2))
        beta = rng.normal(size=(K - 1, 2, 2)); beta -= beta.mean(axis=(1, 2), keepdims=True)
        S = rng.normal(size=(4, K)) * 2
        phi = B2.unary_tables(S, alpha)
        T = tree.child_tables(beta)
        Y, sc = brute(phi, T, tree, K)
        logZ, node, edge = B2.tree_pass(phi, tree, T, "sum")
        lz = np.log(np.exp(sc - sc.max(1, keepdims=True)).sum(1)) + sc.max(1)
        errs["logZ"] = max(errs["logZ"], np.abs(lz - logZ).max())
        P = np.exp(sc - lz[:, None])
        for k in range(K):
            for v in (0, 1):
                errs["node_marg"] = max(errs["node_marg"], np.abs(P[:, Y[:, k] == v].sum(1) - np.exp(node[:, k, v])).max())
        for c in tree.order[1:]:
            p = tree.parent[c]
            for a in (0, 1):
                for b in (0, 1):
                    m = (Y[:, c] == a) & (Y[:, p] == b)
                    errs["edge_marg"] = max(errs["edge_marg"], np.abs(P[:, m].sum(1) - np.exp(edge[c][:, a, b])).max())
        top, MM = B2.tree_pass(phi, tree, T, "max")
        errs["max"] = max(errs["max"], np.abs(top - sc.max(1)).max())
        for k in range(K):
            for v in (0, 1):
                errs["max_marg"] = max(errs["max_marg"], np.abs(MM[:, k, v] - sc[:, Y[:, k] == v].max(1)).max())
        I = np.array([0, 1, -1, 2 % K]); J = np.array([1, 2 % K, -1, 0])
        for a in (0, 1):
            for b in (0, 1):
                topc, MMc = B2.clamped_max_marginals(phi, tree, T, I, J, a, b)
                for n in range(4):
                    m = np.ones(len(Y), dtype=bool) if I[n] < 0 else (Y[:, I[n]] == a) & (Y[:, J[n]] == b)
                    errs["clamped"] = max(errs["clamped"], abs(topc[n] - sc[n, m].max()))
                    for k in range(K):
                        for v in (0, 1):
                            mm = m & (Y[:, k] == v)
                            want = sc[n, mm].max() if mm.any() else None
                            if want is not None:
                                errs["clamped"] = max(errs["clamped"], abs(MMc[n, k, v] - want))
                            else:
                                errs["clamped"] = max(errs["clamped"], 0.0 if MMc[n, k, v] < -1e17 else 1.0)
    rep["tree_errors_max_abs"] = {k: float(v) for k, v in errs.items()}

    # 5. analytic gradient of the tree objective against central differences; the fit lowers the objective
    K = 5
    tree = B2.Tree(K, [(0, 1), (2, 1), (1, 3), (3, 4)])        # one edge stored against the BFS orientation
    N = 400
    S = rng.normal(size=(N, K))
    Y = (rng.random((N, K)) < 0.4).astype(int)
    Y[:, 1] = np.where(rng.random(N) < 0.8, Y[:, 0], Y[:, 1])
    w = rng.uniform(0.5, 1.5, size=N)
    W = w / w.sum()
    E = K - 1
    worst = 0.0
    for trial in range(5):
        th = rng.normal(size=2 * K + 4 * E) * 0.7
        _, g = B2.tree_objective(th, S, Y, W, tree)
        h = 1e-6
        num = np.array([(B2.tree_objective(th + h * e, S, Y, W, tree)[0] - B2.tree_objective(th - h * e, S, Y, W, tree)[0]) / (2 * h)
                        for e in np.eye(len(th))])
        worst = max(worst, float(np.abs(num - g).max()))
    fit = B2.fit_tree_model(S, Y, w, tree)
    start = B2.tree_objective(B2._pack(np.full((K, 2), 0.5), np.zeros((E, 2, 2))), S, Y, W, tree)[0]
    g_opt = B2.tree_objective(B2._pack(fit["alpha"], fit["beta"]), S, Y, W, tree)[1]
    rep["fit_tree"] = {"converged": fit["converged"], "gradient_max_abs_error": worst, "gradient_norm_at_fit": float(np.abs(g_opt).max()),
                       "objective_fit": fit["objective"], "objective_start": float(start)}

    # 6. Algorithm 5 recovers a chain from data generated by that chain
    K = 6
    N = 3000
    S = rng.normal(size=(N, K))
    Y = np.zeros((N, K), dtype=int)
    Y[:, 0] = rng.random(N) < 1 / (1 + np.exp(-S[:, 0]))
    for k in range(1, K):
        Y[:, k] = np.where(rng.random(N) < 0.85, Y[:, k - 1], rng.random(N) < 1 / (1 + np.exp(-S[:, k])))
    tree6, fit6, mi = B2.fit_pgm(S, Y, np.ones(N), n_workers=2)
    rep["chain_recovery"] = {"edges": sorted(tuple(sorted(e)) for e in tree6.edges), "expected": [(k, k + 1) for k in range(K - 1)]}

    # 7-9. interval and union sets against their enumerated definitions
    class Bd:
        pass
    bad = {"interval_size": 0, "interval_member": 0, "union_size": 0, "union_member": 0, "union_superset": 0, "union_subset": 0, "nc": 0}
    for trial in range(25):
        K = 6
        parent = [-1] + [int(rng.integers(0, i)) for i in range(1, K)]
        tree = B2.Tree(K, [(i, parent[i]) for i in range(1, K)])
        alpha = rng.normal(size=(K, 2)); beta = rng.normal(size=(K - 1, 2, 2)) * 1.5; beta -= beta.mean(axis=(1, 2), keepdims=True)
        R = 6
        phi = B2.unary_tables(rng.normal(size=(R, K)), alpha); T = tree.child_tables(beta)
        Yall, sc = brute(phi, T, tree, K)
        top, MM = B2.tree_pass(phi, tree, T, "max")
        thr = top - rng.uniform(0.2, 3.0, size=R)
        b = Bd()
        units = rng.integers(0, len(Yall), size=(R, 3))
        b.unit_region = np.repeat(np.arange(R), 3)
        b.unit_vec = Yall[units.ravel()].astype(np.int8)
        b.cand_region, b.cand_a, b.cand_b = np.arange(R), Yall[rng.integers(0, len(Yall), R)].astype(np.int8), Yall[rng.integers(0, len(Yall), R)].astype(np.int8)
        nc = np.array([[0, 1], [2, 3]])
        ev = B2.interval_eval(b, MM, thr, nc)
        corr = np.corrcoef(rng.normal(size=(50, K)).T)
        evu, (I, J, rok, ral) = B2.union_eval(b, phi, T, tree, MM, thr, corr, nc, return_parts=True)
        for r in range(R):
            inI = np.array([all(MM[r, k, y[k]] >= thr[r] for k in range(K)) for y in Yall])
            nI = inI.sum()
            if (0.0 if nI == 0 else np.log2(nI)) != ev["vol"][r] and not (nI > 0 and abs(np.log2(nI) - ev["vol"][r]) < 1e-12):
                bad["interval_size"] += 1
            if I[r] < 0:
                inU = inI
            else:
                inU = np.zeros(len(Yall), dtype=bool)
                for a in (0, 1):
                    for bb in (0, 1):
                        m = (Yall[:, I[r]] == a) & (Yall[:, J[r]] == bb)
                        if sc[r, m].max() < thr[r]:
                            continue
                        mmc = {(k, v): sc[r, m & (Yall[:, k] == v)].max() if (m & (Yall[:, k] == v)).any() else -np.inf for k in range(K) for v in (0, 1)}
                        inU |= m & np.array([all(mmc[(k, y[k])] >= thr[r] for k in range(K)) for y in Yall])
            nU = inU.sum()
            if abs((0.0 if nU == 0 else np.log2(nU)) - evu["vol"][r]) > 1e-9:
                bad["union_size"] += 1
            if np.any((sc[r] >= thr[r]) & ~inU):
                bad["union_superset"] += 1
            if np.any(inU & ~inI):
                bad["union_subset"] += 1
            idx = {tuple(y): i for i, y in enumerate(Yall)}
            for u in np.where(b.unit_region == r)[0]:
                i = idx[tuple(b.unit_vec[u])]
                bad["interval_member"] += int(ev["unit_cov"][u] != inI[i])
                bad["union_member"] += int(evu["unit_cov"][u] != inU[i])
            el_n = sum(int(inU[Yall[:, j] == 1].any() and inU[Yall[:, k] == 1].any()) for j, k in nc)
            ce_n = sum(int(inU[Yall[:, j] == 1].any() and inU[Yall[:, k] == 1].any() and not inU[(Yall[:, j] == 1) & (Yall[:, k] == 1)].any()) for j, k in nc)
            bad["nc"] += int(el_n != evu["nc_elig"][r]) + int(ce_n != evu["nc_cert"][r])
            el_i = sum(int(inI[Yall[:, j] == 1].any() and inI[Yall[:, k] == 1].any()) for j, k in nc)
            ce_i = sum(int(inI[Yall[:, j] == 1].any() and inI[Yall[:, k] == 1].any() and not inI[(Yall[:, j] == 1) & (Yall[:, k] == 1)].any()) for j, k in nc)
            bad["nc"] += int(el_i != ev["nc_elig"][r]) + int(ce_i != ev["nc_cert"][r])
    rep["set_checks_mismatches"] = bad
    ok = (rep["cluster_quantile_many_mismatches"] == 0 and rep["cluster_coverage_max_abs_error"] < 1e-12 and max(rep["tree_errors_max_abs"].values()) < 1e-8
          and rep["fit_tree"]["converged"] and rep["fit_tree"]["gradient_max_abs_error"] < 1e-6
          and rep["fit_tree"]["gradient_norm_at_fit"] < 1e-4 and rep["fit_tree"]["objective_fit"] < rep["fit_tree"]["objective_start"]
          and rep["chain_recovery"]["edges"] == rep["chain_recovery"]["expected"] and not any(bad.values()))
    rep["PASS"] = bool(ok)
    print(json.dumps(rep, indent=1, default=str))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
