"""
Finite-Dimensional STFT Phase Retrieval & Ambiguity Zero-Set Explorer
=====================================================================
Tests whether a given window g in C^d (or an abstract support mask Omega subset Z_d^2
of the ambiguity function V_f f) admits a non-trivial phase-retrieval collision pair
(f, h) with h != e^{i theta} f such that V_f f|_Omega == V_h h|_Omega.
"""

from __future__ import annotations

import time
import numpy as np
import torch


def stft_matrix_torch(f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """
    Compute V_g f(k, l) = sum_{j=0}^{d-1} f[j] * conj(g[(j - k) mod d]) * exp(-2 pi i j l / d).
    f, g: (..., d) complex tensors -> returns (..., d, d) complex tensor indexed by (k, l).
    """
    d = f.shape[-1]
    idx = (torch.arange(d, device=f.device)[:, None] - torch.arange(d, device=f.device)[None, :]) % d
    # idx[j, k] = (j - k) mod d -> transpose so axis -2 is k, axis -1 is j
    idx_kj = idx.T  # (k, j) -> (j - k) mod d
    g_shift = torch.conj(g[..., idx_kj])  # (..., k, j)
    prod = f[..., None, :] * g_shift      # (..., k, j)
    return torch.fft.fft(prod, dim=-1)    # (..., k, l)


def ambiguity_torch(f: torch.Tensor) -> torch.Tensor:
    """Compute V_f f(k, l) for f of shape (..., d)."""
    return stft_matrix_torch(f, f)


def verify_ambiguity_identity(d: int = 7) -> float:
    """Numerically verify the 2D Fourier relation between |V_g f|^2 and V_f f * conj(V_g g)."""
    rng = np.random.default_rng(42)
    f = torch.tensor(rng.standard_normal(d) + 1j * rng.standard_normal(d), dtype=torch.complex128)
    g = torch.tensor(rng.standard_normal(d) + 1j * rng.standard_normal(d), dtype=torch.complex128)
    Vgf = stft_matrix_torch(f, g)
    Vff = ambiguity_torch(f)
    Vgg = ambiguity_torch(g)

    # 2D DFT relation: sum_{k,l} |V_g f(k,l)|^2 exp(-2pi i (k*a + l*b)/d)
    # Check exact index mapping against Vff * conj(Vgg)
    lhs = torch.fft.fft2(Vgf.abs() ** 2)
    # F_2(|V_g f|^2)(a, b) = d * V_f f(-b, a) * conj(V_g g(-b, a))
    a_idx = torch.arange(d)
    b_idx = torch.arange(d)
    neg_b = (-b_idx) % d
    rhs = d * Vff[neg_b[:, None], a_idx[None, :]].T * torch.conj(Vgg[neg_b[:, None], a_idx[None, :]].T)
    err = (lhs - rhs).abs().max().item()
    return err


def phase_invariant_dist(f: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """
    Phase-invariant distance min_{|c|=1} ||f/||f||_2 - c (h/||h||_2)||_2 in [0, sqrt(2)] for batched (..., d).
    """
    nf = torch.linalg.vector_norm(f, dim=-1).clamp_min(1e-12)
    nh = torch.linalg.vector_norm(h, dim=-1).clamp_min(1e-12)
    fn = f / nf[..., None]
    hn = h / nh[..., None]
    inner = torch.sum(fn * torch.conj(hn), dim=-1).abs().clamp_max(1.0)
    return torch.sqrt((2.0 - 2.0 * inner).clamp_min(0.0))


def search_collision_for_mask(
    d: int,
    support_mask: torch.Tensor,
    batch_size: int = 128,
    steps: int = 800,
    lr: float = 0.05,
    device: str = "cpu",
    seed: int = 0,
    min_sep: float = 0.25,
) -> dict:
    """
    Search for a collision pair (f, h) in C^d x C^d such that:
      - V_f f == V_h h on support_mask (boolean tensor of shape (d, d))
      - phase_invariant_dist(f, h) >= min_sep
    Returns dict with best residual, separation, and whether a collision was found.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    mask = support_mask.to(device=device, dtype=torch.float64)

    # Unconstrained real & imag parameters for (f, h); normalized to unit norm in the loop
    fr = torch.randn((batch_size, d), generator=gen, device=device, dtype=torch.float64, requires_grad=True)
    fi = torch.randn((batch_size, d), generator=gen, device=device, dtype=torch.float64, requires_grad=True)
    hr = torch.randn((batch_size, d), generator=gen, device=device, dtype=torch.float64, requires_grad=True)
    hi = torch.randn((batch_size, d), generator=gen, device=device, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.Adam([fr, fi, hr, hi], lr=lr)

    for step in range(steps):
        opt.zero_grad()
        f = torch.complex(fr, fi)
        h = torch.complex(hr, hi)
        # Normalize f and h to unit norm (V_f f(0,0) = ||f||^2)
        f = f / torch.linalg.vector_norm(f, dim=-1, keepdim=True).clamp_min(1e-12)
        h = h / torch.linalg.vector_norm(h, dim=-1, keepdim=True).clamp_min(1e-12)

        Vff = ambiguity_torch(f)
        Vhh = ambiguity_torch(h)
        diff = (Vff - Vhh) * mask[None, :, :]
        amb_loss = (diff.real.pow(2) + diff.imag.pow(2)).sum(dim=(-2, -1))

        sep = phase_invariant_dist(f, h)
        # Hinge penalty to keep f and h separated up to global phase
        sep_pen = torch.relu(min_sep - sep).pow(2) * 10.0

        loss = (amb_loss + sep_pen).sum()
        loss.backward()
        opt.step()
        if step == int(steps * 0.5):
            for pg in opt.param_groups:
                pg["lr"] *= 0.2
        elif step == int(steps * 0.8):
            for pg in opt.param_groups:
                pg["lr"] *= 0.2

    with torch.no_grad():
        f = torch.complex(fr, fi)
        h = torch.complex(hr, hi)
        f = f / torch.linalg.vector_norm(f, dim=-1, keepdim=True).clamp_min(1e-12)
        h = h / torch.linalg.vector_norm(h, dim=-1, keepdim=True).clamp_min(1e-12)
        Vff = ambiguity_torch(f)
        Vhh = ambiguity_torch(h)
        diff = (Vff - Vhh) * mask[None, :, :]
        res = torch.sqrt((diff.real.pow(2) + diff.imag.pow(2)).sum(dim=(-2, -1)))
        sep = phase_invariant_dist(f, h)

        valid = sep >= (min_sep * 0.8)
        if valid.any():
            valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            best_local = valid_idx[torch.argmin(res[valid_idx])]
            best_res = float(res[best_local].item())
            best_sep = float(sep[best_local].item())
            best_f = f[best_local].cpu().numpy()
            best_h = h[best_local].cpu().numpy()
        else:
            best_res = float("inf")
            best_sep = 0.0
            best_f = None
            best_h = None

    return {
        "d": d,
        "n_zeros": int((mask == 0).sum().item()),
        "n_support": int((mask > 0).sum().item()),
        "best_res": best_res,
        "best_sep": best_sep,
        "collision_found": best_res < 1e-6,
        "f": best_f,
        "h": best_h,
    }


def make_cross_mask(d: int, m: int) -> torch.Tensor:
    """Bartusel (2026) cross mask: ({-m..m} x Z_d) U (Z_d x {-m..m})."""
    idx = torch.arange(d)
    dist = torch.minimum(idx, d - idx)
    in_k = dist <= m
    mask = in_k[:, None] | in_k[None, :]
    return mask


def main() -> None:
    # For small d (d <= 16), CPU avoids CUDA kernel-launch overhead and runs 10-50x faster.
    device = "cpu"
    print(f"Running on device: {device} (CUDA available: {torch.cuda.is_available()})", flush=True)

    err = verify_ambiguity_identity(7)
    print(f"[Sanity] 2D Fourier / Ambiguity identity max error (d=7): {err:.2e}")
    assert err < 1e-12

    print("\n=== 1. Sanity checks on known theoretical regimes (d=6 & d=7) ===")
    # (a) Full support d=6 -> MUST NOT collide
    full_6 = torch.ones((6, 6), dtype=torch.bool)
    r = search_collision_for_mask(6, full_6, batch_size=64, steps=600, device=device, seed=1)
    print(f"d=6 Full support (0 zeros):          collision={r['collision_found']} | best_res={r['best_res']:.2e} | sep={r['best_sep']:.3f}")

    # (b) One vanishing fixed-shift slice V_g g(3, :) (row 3 in (k, l) indexing) -> MUST collide
    vanish_k3_6 = torch.ones((6, 6), dtype=torch.bool)
    vanish_k3_6[3, :] = False  # vanish shift k=3
    r = search_collision_for_mask(6, vanish_k3_6, batch_size=64, steps=600, device=device, seed=2)
    print(f"d=6 Vanishing slice k=3 (6 zeros):   collision={r['collision_found']} | best_res={r['best_res']:.2e} | sep={r['best_sep']:.3f}")

    # (c) Real Hann window in d=6 -> check actual window ambiguity zeros & collision
    hann6 = torch.tensor(np.hanning(6 + 1)[:-1], dtype=torch.complex128)
    Vgg_hann6 = ambiguity_torch(hann6)
    hann6_mask = Vgg_hann6.abs() > 1e-10
    r = search_collision_for_mask(6, hann6_mask, batch_size=64, steps=600, device=device, seed=3)
    print(f"d=6 Hann window ({int((~hann6_mask).sum())} zeros):         collision={r['collision_found']} | best_res={r['best_res']:.2e} | sep={r['best_sep']:.3f}")

    print("\n=== 2. Pushing beyond Bartusel (2026) Cross Bound in Prime Dimensions (d=5, 7) ===")
    # For d=7, Bartusel Theorem 2.6 / Cor 3.2 needs m > (d-1)/4 = 1.5 => m >= 2 (4 zeros).
    # What happens at m = 1 (16 zeros out of 49) or m = 0 (36 zeros out of 49)?
    for d in [5, 7]:
        for m in [0, 1, 2]:
            if 2 * m + 1 >= d:
                continue
            mask = make_cross_mask(d, m)
            t0 = time.time()
            r = search_collision_for_mask(d, mask, batch_size=128, steps=1000, device=device, seed=100 + 10 * d + m)
            dt = time.time() - t0
            print(
                f"d={d} Cross(m={m}) | zeros={r['n_zeros']:2d}/{d*d} ({100*r['n_zeros']/(d*d):4.1f}%) "
                f"| collision={str(r['collision_found']):5s} | best_res={r['best_res']:.2e} | sep={r['best_sep']:.3f} ({dt:.1f}s)"
            )

    print("\n=== 3. Symmetric random zero-sets (Hermitian symmetry V_g g(-k,-l) = e^{...} conj(V_g g(k,l))) in d=5 ===")
    # Note: Ambiguity function zeros always come in symmetric pairs (k,l) and (-k,-l) mod d,
    # and (0,0) is never zero for nonzero g.
    d = 5
    rng = np.random.default_rng(2026)
    # Build list of symmetric pairs in Z_5^2 \ {(0,0)}
    pairs = []
    seen = {(0, 0)}
    for k in range(d):
        for l in range(d):
            if (k, l) in seen:
                continue
            nk, nl = (-k) % d, (-l) % d
            seen.add((k, l))
            seen.add((nk, nl))
            pairs.append([(k, l)] if (k, l) == (nk, nl) else [(k, l), (nk, nl)])

    for n_drop_pairs in [2, 4, 6, 8, 9]:
        n_coll = 0
        n_eval = 0
        trials = 5
        for tr in range(trials):
            chosen = rng.choice(len(pairs), size=n_drop_pairs, replace=False)
            mask = torch.ones((d, d), dtype=torch.bool)
            for idx_p in chosen:
                for (kk, ll) in pairs[idx_p]:
                    mask[kk, ll] = False
            # Skip if a full row or column vanished
            if (mask.sum(dim=0) == 0).any() or (mask.sum(dim=1) == 0).any():
                continue
            n_eval += 1
            r = search_collision_for_mask(d, mask, batch_size=96, steps=800, device=device, seed=500 + 10 * n_drop_pairs + tr)
            if r["collision_found"]:
                n_coll += 1
        print(f"d=5 Random symmetric drop {2*n_drop_pairs:2d}/25 zeros ({100*2*n_drop_pairs/25:4.1f}%): collisions in {n_coll}/{n_eval} evaluated masks")


if __name__ == "__main__":
    main()
