"""Check Cross(m=1) collisions and search all prime-d=7 run-support types.

The continuous phase search is numerical and cannot certify injectivity.  In
particular, a single global phase fixes only one of the time-run phases.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parent / "out" / "verify_cross_m1_results.json"


def fourier(d):
    j = np.arange(d)
    return np.exp(-2j * np.pi * np.outer(j, j) / d) / np.sqrt(d)


def ambiguity(f):
    d = len(f)
    return np.fft.fft(f[None, :] * np.conj(f[(np.arange(d)[None, :] - np.arange(d)[:, None]) % d]), axis=1)


def cross(d):
    q = np.arange(d)
    a = np.minimum(q, d - q) <= 1
    return a[:, None] | a[None, :]


def distance(f, h):
    f, h = f / np.linalg.norm(f), h / np.linalg.norm(h)
    return float(np.sqrt(max(0, 2 - 2 * abs(np.vdot(f, h)))))


def check_pair(f, h):
    d = len(f)
    delta = (ambiguity(f) - ambiguity(h))[cross(d)]
    return {"cross_residual": float(np.linalg.norm(delta)),
            "cross_max_abs": float(np.max(np.abs(delta))),
            "phase_invariant_dist": distance(f, h)}


def encode(z):
    return [[float(v.real), float(v.imag)] for v in z]


def runs(s, d):
    s = set(s)
    starts = sorted(j for j in s if (j - 1) % d not in s)
    out = []
    for j in starts:
        run = []
        while j in s:
            run.append(j)
            j = (j + 1) % d
        out.append(run)
    return out


def independent_supports(d):
    return [s for n in range(1, d // 2 + 1)
            for s in itertools.combinations(range(d), n)
            if all((j + 1) % d not in s for j in s)]


def rank_mod(a, p):
    a = [list(map(lambda v: int(v) % p, row)) for row in a]
    if not a:
        return 0
    nrow, ncol = len(a), len(a[0])
    r = 0
    for c in range(ncol):
        pivot = next((i for i in range(r, nrow) if a[i][c]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        inv = pow(a[r][c], -1, p)
        a[r] = [(v * inv) % p for v in a[r]]
        for i in range(r + 1, nrow):
            factor = a[i][c]
            if factor:
                a[i] = [(u - factor * v) % p for u, v in zip(a[i], a[r])]
        r += 1
        if r == nrow:
            break
    return r


def composite_checks():
    result = {}
    for d in (6, 8, 9):
        F = fourier(d)
        independent = independent_supports(d)
        candidates = []
        max_nullity = 0
        # Evaluation of the cyclotomic integers at a primitive d-th root in
        # F_p.  A nonzero minor modulo p certifies it is nonzero over C.
        p, root = {6: (7, 3), 8: (17, 9), 9: (19, 4)}[d]
        assert pow(root, d, p) == 1 and all(pow(root, k, p) != 1 for k in range(1, d))
        Fmod = [[pow(root, (j * k) % d, p) for k in range(d)] for j in range(d)]
        max_certified_nullity = 0
        for st in independent:
            for sf in independent:
                outside = [j for j in range(d) if j not in sf]
                A = F[np.ix_(outside, st)]
                nullity = len(st) - np.linalg.matrix_rank(A, tol=1e-10)
                max_nullity = max(max_nullity, nullity)
                modular_rank = rank_mod([[Fmod[j][k] for k in st] for j in outside], p)
                max_certified_nullity = max(max_certified_nullity, len(st) - modular_rank)
                if nullity >= 2:
                    candidates.append([list(st), list(sf), int(nullity)])
        row = {"independent_support_pairs": len(independent) ** 2,
               "max_double_lag_zero_subspace_dimension": int(max_nullity),
               "modular_certificate_prime": p,
               "modular_certificate_root": root,
               "max_nullity_upper_bound_from_modular_ranks": max_certified_nullity,
               "dimension_at_least_two": candidates}
        if d in (6, 9):
            assert max_certified_nullity <= 1
        if d == 8:
            # Period 4, supported at even positions.  Both Fourier transforms
            # are supported at even frequencies and all nonzero magnitudes agree.
            f = np.array([1, 0, 1j, 0, 1, 0, 1j, 0], complex)
            h = np.conj(f)
            row["witness"] = {"f": encode(f), "h": encode(h), **check_pair(f, h),
                              "time_lag1_max": float(max(np.max(abs(f * np.conj(np.roll(f, 1)))), np.max(abs(h * np.conj(np.roll(h, 1)))))),
                              "frequency_lag1_max": float(max(np.max(abs(np.fft.fft(f) * np.conj(np.roll(np.fft.fft(f), 1)))), np.max(abs(np.fft.fft(h) * np.conj(np.roll(np.fft.fft(h), 1))))))}
            assert row["witness"]["cross_residual"] < 1e-12
            assert row["witness"]["phase_invariant_dist"] > 0.5
        result[str(d)] = row
    return result


def canonical_multiruns(d):
    out = []
    for mask in range(1, (1 << d) - 1):
        s = tuple(j for j in range(d) if mask >> j & 1)
        if len(runs(s, d)) < 2:
            continue
        if s == min(tuple(sorted((j + shift) % d for j in s)) for shift in range(d)):
            out.append(s)
    return out


def phase_matrix(F, st, sf, rt, rf, angles):
    d = len(F)
    alpha = np.ones(d, complex)
    beta = np.zeros(d, complex)
    # The first time run fixes the one available global phase gauge.
    for run, angle in zip(rt[1:], angles[:len(rt)-1]):
        alpha[run] = np.exp(1j * angle)
    for run, angle in zip(rf, angles[len(rt)-1:]):
        beta[run] = np.exp(1j * angle)
    outside = [j for j in range(d) if j not in sf]
    A = F[np.ix_(outside, st)]
    B = (F * alpha[None, :] - beta[:, None] * F)[:, st]
    return np.vstack((A, B)), alpha, beta


def prime_search():
    d = 7
    F = fourier(d)
    supports = canonical_multiruns(d)
    pairs = [(st, sf) for st in supports for sf in supports if len(st) + len(sf) >= d + 1]
    rng = np.random.default_rng(20261128)
    rows = []
    witnesses = []
    for st, sf in pairs:
        rt, rf = runs(st, d), runs(sf, d)
        n = len(rt) + len(rf) - 1
        def objective(x):
            M, _, _ = phase_matrix(F, st, sf, rt, rf, x)
            sigma = float(np.linalg.svd(M, compute_uv=False)[-1])
            # A collision with full time support requires a genuine change on
            # at least one time run.  Keep the optimizer off the trivial gauge.
            phase_change = max(abs(np.exp(1j * a) - 1) for a in x[:len(rt)-1])
            return sigma + max(0.0, 0.1 - phase_change)
        # Exhaustive 16^3 phase lattice for exactly two runs on each side;
        # higher-run cases use deterministic random starts in their full dimension.
        if n == 3:
            lattice = np.arange(16) * (2 * np.pi / 16)
            samples = np.array(list(itertools.product(lattice, repeat=3)))
        else:
            samples = rng.uniform(0, 2 * np.pi, (256, n))
        vals = np.array([objective(x) for x in samples])
        order = np.argsort(vals)
        best = None
        for ix in order[:3]:
            x0 = samples[ix]
            opt = minimize(objective, x0, method="Powell",
                           options={"maxiter": 90, "xtol": 1e-7, "ftol": 1e-9})
            if best is None or opt.fun < best.fun:
                best = opt
        M, alpha, beta = phase_matrix(F, st, sf, rt, rf, best.x)
        _, sv, vh = np.linalg.svd(M, full_matrices=False)
        f = np.zeros(d, complex)
        f[list(st)] = vh[-1].conj()
        f /= np.linalg.norm(f)
        h = alpha * f
        fhat = F @ f
        actual_st = [j for j in range(d) if abs(f[j]) > 1e-7]
        actual_sf = [j for j in range(d) if abs(fhat[j]) > 1e-7]
        checked = check_pair(f, h)
        nontrivial = checked["phase_invariant_dist"] > 1e-5
        is_witness = sv[-1] < 1e-8 and checked["cross_residual"] < 1e-7 and nontrivial and actual_st == list(st) and actual_sf == list(sf)
        row = {"time_support": list(st), "frequency_support": list(sf),
               "time_runs": len(rt), "frequency_runs": len(rf),
               "free_angles": n, "grid_size": len(samples),
               "grid_min_penalized_sigma": float(vals[order[0]]),
               "refined_min_sigma": float(sv[-1]),
               "phase_invariant_dist": checked["phase_invariant_dist"],
               "cross_residual": checked["cross_residual"],
               "nondegenerate_witness": bool(is_witness)}
        rows.append(row)
        if is_witness:
            witnesses.append({**row, "angles": best.x.tolist(), "f": encode(f), "h": encode(h)})
    return {"canonical_supports": [list(s) for s in supports],
            "support_pairs": len(pairs), "rows": rows, "witnesses": witnesses,
            "conclusion": "non-injective" if witnesses else "no witness found; numerical search is not an injectivity proof"}


def main():
    start = time.perf_counter()
    composite = composite_checks()
    from stft_pr_lab import make_cross_mask, search_collision_for_mask
    for d in (6, 9):
        trial = search_collision_for_mask(d, make_cross_mask(d, 1),
                                          batch_size=192, steps=700,
                                          seed=d, min_sep=0.2)
        composite[str(d)]["independent_nonlinear_search"] = {
            "starts": 192, "steps": 700, "best_residual": trial["best_res"],
            "best_separation": trial["best_sep"],
            "collision_found": trial["collision_found"]}
    prime = prime_search()
    out = {"composite": composite, "prime_7": prime,
           "method_limitations": ["One global phase gauge leaves three angles for a two-run/two-run pair.",
                                  "Finite phase grids and local optimization cannot prove injectivity.",
                                  "A zero singular value is accepted only with full actual supports and a direct ambiguity check."],
           "elapsed_seconds": time.perf_counter() - start}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"d=8 explicit collision: residual={composite['8']['witness']['cross_residual']:.2e}, distance={composite['8']['witness']['phase_invariant_dist']:.3f}")
    for d in (6, 9):
        c = composite[str(d)]
        print(f"d={d}: double-lag-zero scan: {c['independent_support_pairs']} pairs, certified nullity <= {c['max_nullity_upper_bound_from_modular_ranks']}; nonlinear best residual {c['independent_nonlinear_search']['best_residual']:.3g} (no collision certified)")
    print(f"d=7: {prime['support_pairs']} canonical support pairs, {len(prime['witnesses'])} verified collision(s); {prime['conclusion']}")
    print(f"Saved {OUT}; elapsed {out['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
