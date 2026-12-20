#!/usr/bin/env python3
"""
Recovering the hidden set of n genuine models from a broadcast list of 
T real pairwise averages plus (k-1)T cosine-gamma decoys,
using only algebraic constraints on pairwise averages and the total average.

1.project all N_list entries of L onto P=2 fixed unit vectors r_1, r_2 in R^L:
s_i = <L_i, r_1>,  t_i = <L_i, r_2>.
Sort L by s_i and build a hash table on quantized s_i for O(1) 2-D membership lookup.
any real triangle (a,b,c) = (M_ij, M_ik, M_jk) and fourth real entry
d = M_{i,l} satisfies
    d + b - c in L   and   d + b - a in L
on both projections (s and t).  Non-triangles have ~0 hits in the projection screen.

2.fix an anchor entry a in L and scan pairs (b,c) with binary search on s
(and filter by t) to count how many d in L satisfy both d+b-c in L and
d+b-a in L in the projection screen.  For a genuine triangle
(M_ij, M_ik, M_jk), every d = M_{i,l} (l != i,j,k) passes, giving at
least n-3 hits in the projection screen; non-triangles have ~0 hits.

3.any triple (a,b,c) with >= n-3 projection hits is expanded in R^L by growing the
candidate model set C = {X,Y,Z} union {2d-X} for passing d, deduplicating,
and verifying all C(n,2) pairwise averages and the total average in L.
"""
import bisect, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'data', 'results')
sys.path.insert(0, HERE)
import client_float_all as cfa

NS = [10, 20, 40]
PER_CLASS = {10: 15, 20: 8, 40: 4}
GAMMA = 0.99
K = 3
SEEDS = [101, 102, 103]


def build_similar_decoy_list(models, seed, dtype=np.float64, gamma=GAMMA, k=K):
    """Build broadcast list of T real pairwise averages + (k-1)T cosine-gamma decoys."""
    rng = np.random.default_rng(seed)
    n, L = models.shape
    M = models.astype(dtype)
    real = [((M[i] + M[j]) / 2.0).astype(dtype) for i in range(n) for j in range(i + 1, n)]
    real.append(M.mean(axis=0).astype(dtype))
    real_f64 = np.stack(real).astype(np.float64)
    T = len(real_f64)
    decoys = []
    for _ in range(k - 1):
        for j in range(T):
            w = real_f64[j]
            nw = np.linalg.norm(w)
            u = rng.normal(size=L)
            u = u - (u @ w) / (nw * nw + 1e-30) * w
            u = u / (np.linalg.norm(u) + 1e-30)
            q = (gamma * w + np.sqrt(1.0 - gamma * gamma) * nw * u).astype(dtype)
            decoys.append(q.astype(np.float64))
    all_entries = np.vstack([real_f64, np.stack(decoys)])
    perm = rng.permutation(len(all_entries))
    Lst = all_entries[perm]
    o_pos = set(int(np.where(perm == i)[0][0]) for i in range(T))
    scale = float(np.max(np.abs(Lst)))
    tol = (512.0 * float(np.finfo(np.float32).eps) if dtype == np.float32 else 1e-8) * scale
    return Lst, real_f64, o_pos, T, tol


def similarity_preselect_recall(Lst, o_pos, T):
    """Check how many real entries are in the T closest to the list mean."""
    mu = Lst.mean(axis=0)
    d = np.linalg.norm(Lst - mu, axis=1)
    sel = set(np.argsort(d)[:T].tolist())
    return len(sel & o_pos) / T


def algebraic_recover(Lst, n, tol, seed=0):
    """Purely algebraic recovery using 1-D projection hashing + deterministic scan."""
    t0 = time.time()
    N_list, L = Lst.shape
    # Fixed projection basis: this is a hash/filter, not a randomized search.
    rng = np.random.default_rng(seed)
    r1 = rng.normal(size=L); r1 /= np.linalg.norm(r1)
    r2 = rng.normal(size=L); r2 /= np.linalg.norm(r2)
    s = Lst @ r1
    t = Lst @ r2

    # Hash table on quantized s (bin width = 4*tol) for O(1) 2-D membership lookup
    bw = 4.0 * tol
    bins = {}
    for idx in range(N_list):
        key = int(np.floor(s[idx] / bw))
        bins.setdefault(key, []).append(idx)

    def find_proj(s_val, t_val):
        key = int(np.floor(s_val / bw))
        for kb in (key - 1, key, key + 1):
            for idx in bins.get(kb, ()):
                if (abs(s[idx] - s_val) <= 2.0 * tol and
                    abs(t[idx] - t_val) <= 2.0 * tol):
                    return idx
        return -1

    def find_full(vec, s_val, t_val):
        key = int(np.floor(s_val / bw))
        for kb in (key - 1, key, key + 1):
            for idx in bins.get(kb, ()):
                if (abs(s[idx] - s_val) <= 2.0 * tol and
                    abs(t[idx] - t_val) <= 2.0 * tol):
                    if np.linalg.norm(Lst[idx] - vec) <= tol:
                        return idx
        return -1

    def verify_full_set(C_models):
        if len(C_models) != n:
            return False, None
        U = np.stack(C_models)
        #verify all C(n,2) pairwise averages and total average are in Lst
        pos = set()
        for i in range(n):
            for j in range(i + 1, n):
                avg = 0.5 * (U[i] + U[j])
                idx = find_full(avg, float(avg @ r1), float(avg @ r2))
                if idx < 0:
                    return False, None
                pos.add(idx)
        m_avg = U.mean(axis=0)
        idx = find_full(m_avg, float(m_avg @ r1), float(m_avg @ r2))
        if idx < 0:
            return False, None
        pos.add(idx)
        return True, (U, pos)

    #B_STRIDE caps the work per anchor b_idx so a decoy anchor does not cost O(N_list^2).
    B_STRIDE = max(32, N_list // max(2, n - 2))
    triples_tested = 0
    candidates_expanded = 0

    for b_idx in range(N_list):
        sb, tb = s[b_idx], t[b_idx]
        tested_for_b = 0
        for c_idx in range(N_list):
            if c_idx == b_idx:
                continue
            tested_for_b += 1
            if tested_for_b > B_STRIDE:
                break
            triples_tested += 1
            ds = sb - s[c_idx]
            dt = tb - t[c_idx]
            # check how many d in L have d + b - c in L
            passing_d = []
            rem = N_list
            need = n - 3
            for d_idx in range(N_list):
                if d_idx == b_idx or d_idx == c_idx:
                    rem -= 1
                    continue
                if len(passing_d) + rem < need:
                    break
                rem -= 1
                if find_proj(s[d_idx] + ds, t[d_idx] + dt) >= 0:
                    passing_d.append(d_idx)
            if len(passing_d) >= n - 3:
                for a_idx in range(N_list):
                    if a_idx == b_idx or a_idx == c_idx:
                        continue
                    sa_shift = sb - s[a_idx]
                    ta_shift = tb - t[a_idx]
                    da_vec = Lst[b_idx] - Lst[a_idx]
                    db_vec = Lst[b_idx] - Lst[c_idx]
                    both = [d_idx for d_idx in passing_d
                            if find_proj(s[d_idx] + sa_shift, t[d_idx] + ta_shift) >= 0]
                    if len(both) >= n - 3:
                        # filter both by exact L-dimensional membership of d+b-c and d+b-a
                        both = [d_idx for d_idx in both
                                if (find_full(Lst[d_idx] + db_vec, s[d_idx] + ds, t[d_idx] + dt) >= 0 and
                                    find_full(Lst[d_idx] + da_vec, s[d_idx] + sa_shift, t[d_idx] + ta_shift) >= 0)]
                    if len(both) >= n - 3:
                        candidates_expanded += 1
                        a_v, b_v, c_v = Lst[a_idx], Lst[b_idx], Lst[c_idx]
                        X = a_v + c_v - b_v
                        Y = a_v + b_v - c_v
                        Z = b_v + c_v - a_v
                        cands = [X, Y, Z] + [2.0 * Lst[d_idx] - X for d_idx in both]
                        uniq = []
                        for v in cands:
                            if all(np.linalg.norm(v - u) > tol for u in uniq):
                                uniq.append(v)
                        ok, res = verify_full_set(uniq)
                        if ok:
                            U, pos = res
                            return dict(
                                certified=True, U=U, pos=pos,
                                pairs_tested=triples_tested,
                                candidates_expanded=candidates_expanded,
                                time_s=time.time() - t0)
    return dict(certified=False, U=None, pos=None,
                pairs_tested=triples_tested,
                candidates_expanded=candidates_expanded,
                time_s=time.time() - t0)


def main():
    X, y, _ = cfa.load_digits_data()
    rows = []
    for n in NS:
        per_class = PER_CLASS[n]
        cfa.N = n
        #Each trial has its own training split and its own trained models.
        models_by_seed = {}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            parts = cfa.split_clients(y, rng, per_class)
            models, _ = cfa.train_logreg(X, y, parts)
            models_by_seed[seed] = models.astype(np.float64)
        for pname, dtype in (('float32', np.float32), ('float64', np.float64)):
            for seed in SEEDS:
                models = models_by_seed[seed]
                Lst, real, o_pos, T, tol = build_similar_decoy_list(models, seed, dtype=dtype)
                sim_rec = similarity_preselect_recall(Lst, o_pos, T)
                res = algebraic_recover(Lst, n, tol)
                assert res['certified'], f'failed at n={n} {pname} seed={seed}'
                U = res['U']
                ref = models.astype(dtype).astype(np.float64)
                D = np.linalg.norm(U[:, None, :] - ref[None, :, :], axis=2)
                nearest = np.argmin(D, axis=1)
                max_err = float(np.max(np.min(D, axis=1)))
                recovered = int(len(set(nearest.tolist())))
                false_models = n - recovered
                overlap = len(res['pos'] & o_pos)
                row = dict(
                    n=n, precision=pname, seed=seed, training_seed=seed,
                    T=T, list_len=len(Lst), gamma=GAMMA,
                    sim_preselect_recall=round(sim_rec, 4),
                    certified=res['certified'],
                    recovered=recovered, false_models=false_models,
                    max_err=max_err,
                    o_pos_overlap=f'{overlap}/{T}',
                    pairs_tested=res['pairs_tested'],
                    candidates_expanded=res['candidates_expanded'],
                    time_s=round(res['time_s'], 4),
                )
                rows.append(row)
                print(row, flush=True)
    out = dict(ns=NS, gamma=GAMMA, k=K, seeds=SEEDS, projections=2,
               search='deterministic', tolerance_scale='broadcast_list', rows=rows)
    with open(os.path.join(RES, 'algebraic_decoy_recovery_results.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote algebraic_decoy_recovery_results.json')


if __name__ == '__main__':
    main()
