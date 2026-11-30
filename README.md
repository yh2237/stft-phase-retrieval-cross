# Improved Cross-Support Ambiguity Sampling and Composite Obstructions for Finite-Dimensional STFT Phase Retrieval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24660589.svg)](https://doi.org/10.5281/zenodo.24660589)

This repository contains the proof manuscript, formal Lean 4 verification of core combinatorial/arithmetic lemmas, and symbolic/numerical verification scripts answering an open question from D. Bartusel, *Uncertainty Principles as a Tool for STFT Phase Retrieval* ([arXiv:2605.31507](https://arxiv.org/abs/2605.31507), 2026) in the affirmative.

**Paper (PDF):** [`paper/cross_stft_pr.pdf`](paper/cross_stft_pr.pdf)

## Main Results

For $d \ge 2$ and $m \in \mathbb{N}_0$, let
$$
\mathrm{Cross}(m) = (\{-m,\dots,m\} \times \mathbb{Z}_d) \cup (\mathbb{Z}_d \times \{-m,\dots,m\}) \subseteq \mathbb{Z}_d^2.
$$

1. **Theorem 1 (Improved Sufficient Bound for All Dimensions)**:
   For every integer $d \ge 2$ and $m \in \mathbb{N}_0$ with $m > \frac{d-2}{6}$, $V_h h\vert_{\mathrm{Cross}(m)} = V_f f\vert_{\mathrm{Cross}(m)}$ implies $h = \gamma f$ for some $|\gamma| = 1$.
   - Improves Bartusel's bounds ($m > (d-1)/3$ general, $m > (d-1)/4$ prime) for combined ambiguity sampling, single-window STFT phase retrieval ($\mathrm{Cross}(m) \subseteq \mathrm{supp}(V_g g)$), and weak two-window STFT phase retrieval for $(g, \hat{g})$.
   - Increases the asymptotically permitted square zero-hole in $V_g g$ to $\simeq \frac{4}{9}d^2$ ($\approx 44.4\%$) for all dimensions $d \ge 6$ (compared to $\frac{1}{9}d^2$ general and $\frac{1}{4}d^2$ prime).
2. **Theorem 2 (Explicit Composite Obstruction Family)**:
   For $m \in \mathbb{N}$ ($m \ge 1$) and $d = a q$ with $a \ge m+1$ and $q \ge 2m+2$, an explicit closed-form pair $(f, h)$ breaks injectivity on $\mathrm{Cross}(m)$.
   - Proves exact sharpness of Theorem 1 at $d \in \{8, 10, 12\}$ ($m=1$ fails, $m=2$ succeeds) and $d = 18$ ($m=2$ fails, $m=3$ succeeds); these are the only dimensions where Theorem 2 applies at $m = \lfloor (d-2)/6 \rfloor \ge 1$.
   - Yields a near-complete classification of $\mathrm{Cross}(1)$ in composite dimensions: injective for $d \in \{4, 6\}$, and non-injective for every composite $d \ge 8$ except possibly $d = 9$.
3. **Corollary 3 (Weak vs. Strong Two-Window Phase Retrieval)**:
   For windows $g$ with $\mathrm{supp}(V_g g) = \{-m,\dots,m\} \times \mathbb{Z}_d$, the pair $(g, \hat{g})$ does weak two-window phase retrieval if and only if $\mathrm{Cross}(m)$ is injective.
   - In prime dimensions with $\frac{d-2}{6} < m \le \frac{d-1}{4}$, such pairs do weak but not strong two-window phase retrieval (combining Theorem 1 with Bartusel's Corollary 2.8).
   - Whenever $d = aq$ with $a \ge m+1$ and $q \ge 2m+2$ (Theorem 2), such pairs fail even weak two-window phase retrieval.

## Repository Structure

- `paper/cross_stft_pr.tex` — LaTeX manuscript with full proofs and corollaries.
- `paper/cross_stft_pr.pdf` — Compiled PDF of the manuscript (pdfLaTeX).
- `proof_cross_m.md` — Markdown version of the complete proofs.
- `CrossBound.lean` — Lean 4 formal proof of the combinatorial/arithmetic case-analysis core of Theorem 1 (zero `sorry`, standard axioms `[propext, Quot.sound]`).
- `Theorem2Core.lean` — Lean 4 formal proof of the time/frequency separation lemmas in Theorem 2 and the composite factorization lemma in Corollary 2 (zero `sorry`, standard axioms only).
- `verify_cross_theorems.py` — Exact SymPy symbolic verification of Theorem 2, exhaustive check of the reduced `(d, m, r, s)` lower-bound inequalities of Theorem 1 up to $d \le 18$, and numerical 2D STFT verification up to $d \le 60$.
- `stft_pr_lab.py`, `exp_d5_d7.py`, `verify_cross_m1.py` — Exploratory numerical search scripts.

## Verification Scope & Reproduction

> **Note on formalization scope**: `CrossBound.lean` and `Theorem2Core.lean` formally verify the combinatorial case analysis, modular separation, and composite factorization cores in standalone Lean 4 (without Mathlib). The DFT/STFT analytic steps are verified by hand, by exact SymPy symbolic algebra, and by independent adversarial review.

```bash
# Install Python dependencies (numpy, sympy for core verification; scipy, torch for exploratory scripts)
pip install -r requirements.txt

# Exact symbolic (SymPy) and numerical verification
python verify_cross_theorems.py

# Lean 4 formal verification (tested with Lean 4.36.0)
lean CrossBound.lean
lean Theorem2Core.lean

# Rebuild the PDF (run twice to resolve cross-references)
cd paper && pdflatex cross_stft_pr.tex && pdflatex cross_stft_pr.tex
```

## AI-Assisted Research Disclosure

The proof strategy, composite counterexample construction, verification scripts, and Lean 4 core formalizations were developed with AI assistance (Gemini), and independently audited by separate models (Codex / Claude) alongside symbolic (SymPy) and formal (Lean 4) checks.

## Licensing

- Source code and Lean 4 files (`*.py`, `*.lean`): **MIT License**
- Manuscript, proofs, and accompanying text/data (`paper/`, `proof_cross_m.md`, `README.md`): **CC BY 4.0**
