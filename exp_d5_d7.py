"""
Exhaustive d=5 (4-zero symmetric masks) classification & d=7 Cross(m=1) deep counterexample search.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
import torch

from stft_pr_lab import ambiguity_torch, make_cross_mask, phase_invariant_dist


def batched_search_masks(
    d: int,
    masks: torch.Tensor,
    starts_per_mask: int = 32,
    steps: int = 700,
    lr: float = 0.06,
    min_sep: float = 0.25,
    seed: int = 42,
    device: str = "cpu",
    sparse_fraction: float = 0.0,
) -> list[dict]:
    """
    Search collisions across M masks simultaneously in one batched PyTorch run.
    masks: (M, d, d) boolean tensor
    """
    M = masks.shape[0]
    B = starts_per_mask
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    m_f = masks.to(device=device, dtype=torch.float64)[:, None, :, :]  # (M, 1, d, d)

    fr = torch.randn((M, B, d), generator=gen, device=device, dtype=torch.float64)
    fi = torch.randn((M, B, d), generator=gen, device=device, dtype=torch.float64)
    hr = torch.randn((M, B, d), generator=gen, device=device, dtype=torch.float64)
    hi = torch.randn((M, B, d), generator=gen, device=device, dtype=torch.float64)

    if sparse_fraction > 0.0:
        n_sp = int(B * sparse_fraction)
        # Initialize half of sparse starts as time-localized, half as frequency-localized
        for b in range(n_sp):
            k_supp = 2 + (b % max(1, d - 2))
            supp_mask = torch.zeros((M, d), device=device, dtype=torch.float64)
            for m_idx in range(M):
                idx = torch.randperm(d, generator=gen, device=device)[:k_supp]
                supp_mask[m_idx, idx] = 1.0
            if b < n_sp // 2:
                fr[:, b, :] *= supp_mask
                fi[:, b, :] *= supp_mask
                hr[:, b, :] *= supp_mask
                hi[:, b, :] *= supp_mask
            else:
                # Frequency-localized: create in Fourier domain then IFFT
                zf = torch.complex(fr[:, b, :] * supp_mask, fi[:, b, :] * supp_mask)
                zh = torch.complex(hr[:, b, :] * supp_mask, hi[:, b, :] * supp_mask)
                tf = torch.fft.ifft(zf, dim=-1)
                th = torch.fft.ifft(zh, dim=-1)
                fr[:, b, :], fi[:, b, :] = tf.real, tf.imag
                hr[:, b, :], hi[:, b, :] = th.real, th.imag

    fr.requires_grad_(True)
    fi.requires_grad_(True)
    hr.requires_grad_(True)
    hi.requires_grad_(True)

    opt = torch.optim.Adam([fr, fi, hr, hi], lr=lr)

    for step in range(steps):
        opt.zero_grad()
        f = torch.complex(fr, fi)
        h = torch.complex(hr, hi)
        f = f / torch.linalg.vector_norm(f, dim=-1, keepdim=True).clamp_min(1e-12)
        h = h / torch.linalg.vector_norm(h, dim=-1, keepdim=True).clamp_min(1e-12)

        Vff = ambiguity_torch(f)
        Vhh = ambiguity_torch(h)
        diff = (Vff - Vhh) * m_f
        amb_loss = (diff.real.pow(2) + diff.imag.pow(2)).sum(dim=(-2, -1))
        sep = phase_invariant_dist(f, h)
        sep_pen = torch.relu(min_sep - sep).pow(2) * 10.0

        loss = (amb_loss + sep_pen).sum()
        loss.backward()
        opt.step()

        if step == int(steps * 0.45) or step == int(steps * 0.75):
            for pg in opt.param_groups:
                pg["lr"] *= 0.2

    results = []
    with torch.no_grad():
        f = torch.complex(fr, fi)
        h = torch.complex(hr, hi)
        f = f / torch.linalg.vector_norm(f, dim=-1, keepdim=True).clamp_min(1e-12)
        h = h / torch.linalg.vector_norm(h, dim=-1, keepdim=True).clamp_min(1e-12)
        Vff = ambiguity_torch(f)
        Vhh = ambiguity_torch(h)
        diff = (Vff - Vhh) * m_f
        res = torch.sqrt((diff.real.pow(2) + diff.imag.pow(2)).sum(dim=(-2, -1)))
        sep = phase_invariant_dist(f, h)

        for i in range(M):
            valid = sep[i] >= (min_sep * 0.8)
            if valid.any():
                vi = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                best_j = vi[torch.argmin(res[i, vi])]
                best_res = float(res[i, best_j].item())
                best_sep = float(sep[i, best_j].item())
            else:
                best_res = float("inf")
                best_sep = 0.0
            results.append({
                "best_res": best_res,
                "best_sep": best_sep,
                "collision": best_res < 1e-5,
            })
    return results


def classify_d5_4zeros(device: str = "cpu") -> dict:
    d = 5
    # 12 antipodal pairs in Z_5^2 \ {(0,0)}
    pairs = []
    seen = {(0, 0)}
    for k in range(d):
        for l in range(d):
            if (k, l) in seen:
                continue
            nk, nl = (-k) % d, (-l) % d
            seen.add((k, l))
            seen.add((nk, nl))
            pairs.append(((k, l), (nk, nl)))

    combos = list(itertools.combinations(range(len(pairs)), 2))  # 66 combos
    masks = torch.ones((len(combos), d, d), dtype=torch.bool)
    zero_sets = []
    for idx, (i, j) in enumerate(combos):
        zs = [pairs[i][0], pairs[i][1], pairs[j][0], pairs[j][1]]
        zero_sets.append(zs)
        for (k, l) in zs:
            masks[idx, k, l] = False

    t0 = time.time()
    res = batched_search_masks(
        d, masks, starts_per_mask=32, steps=800, lr=0.06, seed=101, device=device, sparse_fraction=0.5
    )
    dt = time.time() - t0

    # Geometric invariant for 2 antipodal pairs {±v1, ±v2} in F_5^2:
    # det(v1, v2) mod 5 == 0 <=> collinear (all 4 points + (0,0) lie on a 1D subspace of F_5^2)!
    collinear_coll = 0
    collinear_tot = 0
    noncollinear_coll = 0
    noncollinear_tot = 0
    details = []
    for idx, (i, j) in enumerate(combos):
        v1 = pairs[i][0]
        v2 = pairs[j][0]
        det = (v1[0] * v2[1] - v1[1] * v2[0]) % d
        is_collinear = (det == 0)
        if is_collinear:
            collinear_tot += 1
            if res[idx]["collision"]:
                collinear_coll += 1
        else:
            noncollinear_tot += 1
            if res[idx]["collision"]:
                noncollinear_coll += 1
        details.append({
            "v1": v1,
            "v2": v2,
            "det_mod5": int(det),
            "collinear_with_origin": is_collinear,
            "collision": res[idx]["collision"],
            "best_res": res[idx]["best_res"],
            "best_sep": res[idx]["best_sep"],
        })

    print(f"[d=5 Exhaustive 66 symmetric 4-zero masks] done in {dt:.1f}s", flush=True)
    print(f"  Collinear with (0,0) (det=0 mod 5, i.e., 1D subspace minus origin): {collinear_coll}/{collinear_tot} collisions", flush=True)
    print(f"  Non-collinear (det!=0 mod 5):                                       {noncollinear_coll}/{noncollinear_tot} collisions", flush=True)
    for row in details:
        if row["collision"] or row["best_res"] < 1e-2:
            print(f"    v1={row['v1']} v2={row['v2']} det={row['det_mod5']} coll={row['collision']} res={row['best_res']:.2e} sep={row['best_sep']:.3f}", flush=True)
    return {
        "collinear_coll": collinear_coll,
        "collinear_tot": collinear_tot,
        "noncollinear_coll": noncollinear_coll,
        "noncollinear_tot": noncollinear_tot,
        "details": details,
    }


def deep_search_cross(device: str = "cpu") -> list[dict]:
    out = []
    configs = [
        (5, 1, 256, 1200),
        (7, 1, 512, 1500),
        (11, 1, 256, 1200),
        (11, 2, 256, 1200),
    ]
    for d, m, starts, steps in configs:
        mask = make_cross_mask(d, m)[None, :, :]
        t0 = time.time()
        res = batched_search_masks(
            d, mask, starts_per_mask=starts, steps=steps, lr=0.05, seed=200 + 10 * d + m,
            device=device, sparse_fraction=0.5,
        )[0]
        dt = time.time() - t0
        n_zeros = int((~mask).sum().item())
        rec = {
            "d": d, "m": m, "n_zeros": n_zeros, "total": d * d,
            "zero_pct": round(100.0 * n_zeros / (d * d), 1),
            **res, "sec": round(dt, 1),
        }
        out.append(rec)
        print(
            f"[Cross] d={d:2d} m={m} | zeros={n_zeros:3d}/{d*d:3d} ({rec['zero_pct']:4.1f}%) "
            f"| collision={str(rec['collision']):5s} | best_res={rec['best_res']:.2e} | sep={rec['best_sep']:.3f} ({dt:.1f}s)",
            flush=True,
        )
    return out


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)
    d5_res = classify_d5_4zeros(device=device)
    cross_res = deep_search_cross(device=device)
    out_path = Path(__file__).resolve().parent / "out" / "results_d5_d7.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(
        json.dumps({"d5_4zeros": d5_res, "cross": cross_res}, indent=2), encoding="utf-8"
    )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
