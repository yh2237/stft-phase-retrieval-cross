"""Rigorous verification script for Theorems 1 and 2 in proof_cross_m.md.

1. Exhaustively verifies the reduced (d, m, r, s) combinatorial lower-bound
   inequalities (3)-(5) of Theorem 1 over all valid tuples up to d=18.
2. Symbolically verifies Theorem 2's closed-form collision (f, h) using SymPy
   exact arithmetic (zero approximation error) for multiple (d, m, a, q).
3. Numerically verifies Theorem 2 across all composite d <= 60 for m = 1, 2, 3, 4.
"""

from __future__ import annotations

import math
import numpy as np
import sympy as sp


def verify_theorem1_combinatorial(d_max: int = 18) -> None:
    """Exhaustively check the reduced (d, m, r, s) lower-bound inequalities from (3)-(5)."""
    checked = 0
    for d in range(2, d_max + 1):
        for m in range(1, d):
            if not (6 * m > d - 2):
                continue
            # Check if ANY r >= 2, s >= 2 with sum(c_a + g_a) = d, c_a >= 1, g_a >= m
            # can satisfy max_a(g_{a-1} + c_a + g_a) + s*m <= d - 1 AND its dual.
            max_r = d // (m + 1)
            for r in range(2, max_r + 1):
                for s in range(2, max_r + 1):
                    # Lower bound on max_a L_a from (3) and (5).
                    min_possible_max_L = max(2 * m + 1, math.ceil((d + r * m) / r))
                    min_possible_max_L_dual = max(2 * m + 1, math.ceil((d + s * m) / s))
                    cond_t = (min_possible_max_L + s * m <= d - 1)
                    cond_f = (min_possible_max_L_dual + r * m <= d - 1)
                    assert not (cond_t and cond_f), (
                        f"Counterexample to Theorem 1 inequality at d={d}, m={m}, r={r}, s={s}!"
                    )
                    checked += 1
    print(f"[PASS] Theorem 1 combinatorial core verified across {checked} (d,m,r,s) tuples (d <= {d_max}).")


def verify_theorem2_symbolic() -> None:
    """Exact SymPy verification (zero floating-point error) of Theorem 2."""
    cases = [
        (8, 1, 2, 4),
        (10, 1, 2, 5),
        (12, 1, 2, 6),
        (12, 1, 3, 4),
        (15, 1, 3, 5),
        (18, 2, 3, 6),
    ]
    for d, m, a, q in cases:
        assert d == a * q and a >= m + 1 and q >= 2 * m + 2
        w = sp.exp(-2 * sp.pi * sp.I / d)
        fA = [sp.Integer(1) if j % q == 0 else sp.Integer(0) for j in range(d)]
        fB = [
            sp.I if (j % q == m + 1 or j % q == q - (m + 1)) else sp.Integer(0)
            for j in range(d)
        ]
        f = [fA[j] + fB[j] for j in range(d)]
        h = [fA[j] - fB[j] for j in range(d)]

        # 1. Check non-proportionality: h[0]/f[0] = 1 != -1 = h[m+1]/f[m+1]
        assert h[0] == f[0] and f[0] != 0
        assert h[m + 1] == -f[m + 1] and f[m + 1] != 0

        # 2. Check time lags k in {-m..m}
        for k in range(-m, m + 1):
            for j in range(d):
                diff_t = sp.simplify(h[j] * sp.conjugate(h[(j - k) % d]) - f[j] * sp.conjugate(f[(j - k) % d]))
                assert diff_t == 0, f"Time lag failed at d={d}, m={m}, k={k}, j={j}"

        # 3. Check DFTs symbolically
        f_hat = [sp.simplify(sum(f[j] * (w ** (j * l)) for j in range(d))) for l in range(d)]
        h_hat = [sp.simplify(sum(h[j] * (w ** (j * l)) for j in range(d))) for l in range(d)]

        # Verify support of f_hat, h_hat subset of a*Z_d and |h_hat|^2 == |f_hat|^2
        for l in range(d):
            if l % a != 0:
                assert sp.simplify(sp.expand_complex(f_hat[l])) == 0 and sp.simplify(sp.expand_complex(h_hat[l])) == 0, f"Freq support failed at l={l}"
            else:
                assert sp.simplify(sp.expand_complex(h_hat[l] - sp.conjugate(f_hat[l]))) == 0, f"Freq conj failed at l={l}"
        print(f"  [SymPy EXACT] d={d:2d}, m={m} (a={a}, q={q}): 100% exact zero on Cross({m})!")
    print("[PASS] Theorem 2 symbolic verification complete.")


def verify_theorem2_numeric(d_max: int = 60) -> None:
    """Numerical check of V_f f == V_h h on Cross(m) and non-proportionality for one valid (a, q) per (d, m)."""
    total = 0
    for m in (1, 2, 3, 4):
        for d in range(4, d_max + 1):
            for a in range(m + 1, d):
                if d % a == 0 and d // a >= 2 * m + 2:
                    q = d // a
                    fA = np.array([1.0 if j % q == 0 else 0.0 for j in range(d)], dtype=np.complex128)
                    fB = np.array([1.0j if (j % q == m + 1 or j % q == q - m - 1) else 0.0 for j in range(d)], dtype=np.complex128)
                    f, h = fA + fB, fA - fB

                    def amb(x: np.ndarray) -> np.ndarray:
                        idx = (np.arange(d)[None, :] - np.arange(d)[:, None]) % d
                        return np.fft.fft(x[None, :] * np.conj(x[idx]), axis=1)

                    idx = np.arange(d)
                    in_m = np.minimum(idx, d - idx) <= m
                    cross = in_m[:, None] | in_m[None, :]
                    err = float(np.max(np.abs((amb(f) - amb(h))[cross])))
                    assert (
                        abs(f[0]) > 0.5 and abs(f[m + 1]) > 0.5
                        and abs(h[0] - f[0]) < 1e-12 and abs(h[m + 1] + f[m + 1]) < 1e-12
                    ), (
                        f"Non-proportionality check failed: d={d}, m={m}"
                    )
                    assert err < 1e-12, f"Numeric check failed: d={d}, m={m}, err={err}"
                    total += 1
                    break
    print(f"[PASS] Theorem 2 numeric 2D STFT verification passed on {total} (d, m) pairs (d <= {d_max}).")


if __name__ == "__main__":
    verify_theorem1_combinatorial(d_max=18)
    verify_theorem2_symbolic()
    verify_theorem2_numeric(d_max=60)
