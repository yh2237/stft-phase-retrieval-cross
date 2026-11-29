# Improved Ambiguity Sampling and Composite Obstructions for Finite-Dimensional STFT Phase Retrieval

**Target Problem**: Open question in D. Bartusel, *Uncertainty Principles as a Tool for STFT Phase Retrieval*, arXiv:2605.31507 (May 2026).

---

## 1. Setup and Notation

Fix an integer $d \ge 2$ and identify signals $f \in \mathbb{C}^d$ with functions $f : \mathbb{Z}_d \to \mathbb{C}$. Define the discrete Fourier transform
$$\hat{f}_l = (\mathcal{F} f)_l := \sum_{j=0}^{d-1} f_j z_l^j, \qquad z_l := e^{-2\pi i l / d} \quad (l \in \mathbb{Z}_d),$$
and the finite-dimensional short-time Fourier transform (STFT) with window $g \in \mathbb{C}^d$:
$$V_g f(k, l) := \sum_{j=0}^{d-1} f_j \overline{g_{j-k}} e^{-2\pi i j l / d} \qquad (k, l \in \mathbb{Z}_d).$$
For $m \in \mathbb{N}_0$, define the cross-shaped ambiguity sampling set
$$\mathrm{Cross}(m) := \big(\{-m, \dots, m\} \times \mathbb{Z}_d\big) \cup \big(\mathbb{Z}_d \times \{-m, \dots, m\}\big) \subseteq \mathbb{Z}_d^2.$$
When $0 \le m < \frac{d-1}{2}$, its complement is the square zero-hole
$$M_d(m) := \mathbb{Z}_d^2 \setminus \mathrm{Cross}(m) = \{m+1, \dots, d-m-1\}^2, \qquad |M_d(m)| = (d - 2m - 1)^2.$$

Let $\mathbb{T} := \{z \in \mathbb{C} : |z| = 1\}$. We use the following terminology (cf. Bartusel 2026):
- A sampling set $\Omega \subseteq \mathbb{Z}_d^2$ is **injective** (for ambiguity sampling) if $V_h h\vert_{\Omega} = V_f f\vert_{\Omega}$ implies $h \in \mathbb{T} f$ for all $f, h \in \mathbb{C}^d$.
- A signal $f \in \mathbb{C}^d$ is **phase retrievable** with respect to a window $g \in \mathbb{C}^d$ if $|V_g h| = |V_g f|$ implies $h \in \mathbb{T} f$, and $g$ **does (single-window) STFT phase retrieval** if every $f \in \mathbb{C}^d$ is phase retrievable with respect to $g$.
- A pair of windows $(g_1, g_2)$ **does weak two-window phase retrieval** if $|V_{g_1} h| = |V_{g_1} f|$ and $|V_{g_2} h| = |V_{g_2} f|$ jointly imply $h \in \mathbb{T} f$ for all $f, h \in \mathbb{C}^d$, and **does strong two-window phase retrieval** if every $f \in \mathbb{C}^d$ is phase retrievable with respect to at least one of $g_1$ or $g_2$.

Bartusel (arXiv:2605.31507, Theorem 2.6 & Corollaries 3.1–3.2) proved via *strong* two-window phase retrieval that $\mathrm{Cross}(m)$ is sufficient for ambiguity sampling (and hence single-window STFT phase retrieval whenever $\mathrm{Cross}(m) \subseteq \mathrm{supp}(V_g g)$) for:
- $m > \frac{d-1}{3}$ in general dimensions ($|M_d| \approx \frac{1}{9} d^2 \approx 11.1\%$), and
- $m > \frac{d-1}{4}$ in prime dimensions ($|M_d| \approx \frac{1}{4} d^2 = 25.0\%$).

While $m > \frac{d-1}{4}$ is sharp for *strong* two-window phase retrieval in prime dimensions (Bartusel 2026, Corollary 2.8), Bartusel noted that it is unknown whether the *combined* (weak) measurements $|V_g f|$ and $|V_{\hat{g}} f|$ suffice in this situation, and that this sharpness does not necessarily carry over to $\mathrm{Cross}(m)$ ambiguity sampling and single-window STFT phase retrieval (Sections 2–3).

We answer this question affirmatively by proving that $m > \frac{d-2}{6}$ suffices for ambiguity-sample recovery in **every** dimension $d \ge 2$ (allowing a zero-hole in $V_g g$ of cardinality $\simeq \frac{4}{9} d^2 \approx 44.4\%$ of $\mathbb{Z}_d^2$), and we construct an explicit closed-form family of counterexamples in composite dimensions showing exact sharpness at $d \in \{8, 10, 12, 18\}$ and settling non-injectivity of $\mathrm{Cross}(1)$ for every composite $d \ge 8$ with $d \neq 9$.

---

## 2. Main Positive Result: $m > \frac{d-2}{6}$ for All Dimensions $d \ge 2$

**Theorem 1 (Improved Cross-Support Sampling Bound).**
*Let $d \ge 2$ be any integer and let $m \in \mathbb{N}_0$ satisfy*
$$m > \frac{d - 2}{6}.$$
*If $f, h \in \mathbb{C}^d$ satisfy $V_h h\vert_{\mathrm{Cross}(m)} = V_f f\vert_{\mathrm{Cross}(m)}$, then there exists $\gamma \in \mathbb{T} = \{z \in \mathbb{C} : |z| = 1\}$ such that $h = \gamma f$.*

**Proof.**
If $f = 0$, then $\|h\|_2^2 = V_h h(0,0) = V_f f(0,0) = 0$, so $h = 0$. Assume $f \neq 0$ and suppose for the sake of contradiction that $h \notin \mathbb{T} f$. Since $d \ge 2$ and $m > \frac{d-2}{6} \ge 0$, we have $m \ge 1$.

**Step 1 (Time-domain component-gap decomposition).**
For each fixed $k \in \{-m, \dots, m\}$, we have $V_h h(k, l) = V_f f(k, l)$ for all $l \in \mathbb{Z}_d$. Applying the 1D inverse DFT in $l$ gives
$$h_j \overline{h_{j-k}} = f_j \overline{f_{j-k}} \qquad \forall j \in \mathbb{Z}_d, \ \forall k \in \{-m, \dots, m\}. \tag{1}$$
Setting $k = 0$ yields $|h_j|^2 = |f_j|^2$ for all $j \in \mathbb{Z}_d$, hence $S := \mathrm{supp}(f) = \mathrm{supp}(h) \neq \emptyset$. For $j \in S$, define $\alpha(j) := h_j / f_j \in \mathbb{T}$. By (1), whenever $j_1, j_2 \in S$ satisfy $\mathrm{dist}_{\mathbb{Z}_d}(j_1, j_2) \le m$ (where $\mathrm{dist}_{\mathbb{Z}_d}(j_1, j_2) := \min\{(j_1 - j_2) \bmod d,\, (j_2 - j_1) \bmod d\}$), we have
$$h_{j_1} \overline{h_{j_2}} = f_{j_1} \overline{f_{j_2}} \neq 0 \implies \alpha(j_1) = \alpha(j_2).$$

Consider the graph on $S$ where $j_1, j_2 \in S$ are adjacent if $\mathrm{dist}_{\mathbb{Z}_d}(j_1, j_2) \le m$. Because $S$ lies on the cycle $\mathbb{Z}_d$, any two distinct connected components $C_a, C_b$ are separated in cyclic order by maximal blocks of consecutive zeros of $f$ of length at least $m$. Let $G_1, \dots, G_r$ ($r \ge 0$) be the maximal contiguous cyclic blocks of $\mathbb{Z}_d \setminus S$ of length $|G_a| \ge m$. If $r = 0$, the graph on $S$ is connected, so $\alpha$ is constant on $S$ and $h \in \mathbb{T} f$, a contradiction; similarly, if $r = 1$, removing a single zero block leaves a single connected component on $S$, again forcing $h \in \mathbb{T} f$. Thus $r \ge 2$.

Removing $G_1, \dots, G_r$ partitions $\mathbb{Z}_d$ into $r$ pairwise disjoint contiguous cyclic intervals $\widetilde{C}_1, \dots, \widetilde{C}_r$ alternating cyclically with $G_1, \dots, G_r$:
$$\mathbb{Z}_d = \widetilde{C}_1 \sqcup G_1 \sqcup \widetilde{C}_2 \sqcup G_2 \sqcup \dots \sqcup \widetilde{C}_r \sqcup G_r,$$
where $|\widetilde{C}_a| \ge 1$ (since each $\widetilde{C}_a$ begins and ends at elements of $S$), $|G_a| \ge m$, and
$$\sum_{a=1}^r \big(|\widetilde{C}_a| + |G_a|\big) = d.$$
Moreover, within each $\widetilde{C}_a$, every consecutive pair of elements of $S \cap \widetilde{C}_a$ has cyclic distance at most $m$ (otherwise there would be a zero block of length $\ge m$ inside $\widetilde{C}_a$). Hence there exists a constant $\alpha_a \in \mathbb{T}$ such that $h_j = \alpha_a f_j$ for all $j \in S \cap \widetilde{C}_a$, and since $f_j = h_j = 0$ on $\widetilde{C}_a \setminus S$, we have $h_j = \alpha_a f_j$ for **all** $j \in \widetilde{C}_a$.

**Step 2 (Frequency-domain decomposition by time-frequency duality).**
By time-frequency duality of the discrete STFT (Bartusel 2026, Lemma 2.2(c)),
$$V_{\hat{f}} \hat{f}(k, l) = d \cdot e^{-2\pi i k l / d} V_f f(-l, k).$$
Since $\mathrm{Cross}(m)$ is invariant under $(k, l) \mapsto (-l, k)$, the assumption $V_h h\vert_{\mathrm{Cross}(m)} = V_f f\vert_{\mathrm{Cross}(m)}$ implies $V_{\hat{h}} \hat{h}\vert_{\mathrm{Cross}(m)} = V_{\hat{f}} \hat{f}\vert_{\mathrm{Cross}(m)}$. Since the DFT is linear and injective, $\hat{f} \neq 0$ and $\hat{h} \notin \mathbb{T} \hat{f}$, so applying Step 1 to $(\hat{f}, \hat{h})$ shows that $\widehat{S} := \mathrm{supp}(\hat{f}) = \mathrm{supp}(\hat{h})$ admits $s \ge 2$ pairwise disjoint maximal contiguous zero blocks $\widehat{G}_1, \dots, \widehat{G}_s \subseteq \mathbb{Z}_d \setminus \widehat{S}$ of lengths $|\widehat{G}_b| \ge m$, alternating with $s$ nonempty cyclic intervals $\widetilde{\widehat{C}}_1, \dots, \widetilde{\widehat{C}}_s$. In particular, the number of zeros of $\hat{f}$ satisfies
$$Z(\hat{f}) := |\mathbb{Z}_d \setminus \widehat{S}| \ge \sum_{b=1}^s |\widehat{G}_b| \ge s m. \tag{2}$$

**Step 3 (Phase-cancellation difference signal and polynomial-degree bound).**
Fix any $a \in \{1, \dots, r\}$ and consider the difference signal
$$u_a := h - \alpha_a f \in \mathbb{C}^d.$$
Because $h \notin \mathbb{T} f$, we have $u_a \neq 0$. By Step 1, $u_a$ vanishes identically on the contiguous cyclic block
$$B_a := G_{a-1} \cup \widetilde{C}_a \cup G_a$$
(with indices modulo $r$). Since $r \ge 2$, the blocks $G_{a-1}$, $\widetilde{C}_a$, and $G_a$ are pairwise disjoint, so $B_a$ has length
$$L_a := |B_a| = |G_{a-1}| + |\widetilde{C}_a| + |G_a| \ge 2m + 1. \tag{3}$$
Applying a cyclic translation $T_{k_0} u_a$ so that $B_a$ is mapped to $\{d - L_a, \dots, d - 1\}$ yields $\mathrm{supp}(T_{k_0} u_a) \subseteq \{0, 1, \dots, d - 1 - L_a\}$. Then
$$(\widehat{T_{k_0} u_a})_l = \sum_{j=0}^{d - 1 - L_a} (T_{k_0} u_a)_j z_l^j$$
is a nonzero polynomial of degree at most $d - 1 - L_a$ evaluated at the $d$ distinct $d$-th roots of unity $z_0, \dots, z_{d-1}$, and therefore has at most $d - 1 - L_a$ zeros in $\mathbb{Z}_d$. Since translation only multiplies the DFT by a nowhere-vanishing phase factor $z_l^{k_0}$, $\widehat{u_a}$ has at most $d - 1 - L_a$ zeros.

On the other hand, $\widehat{u_a} = \hat{h} - \alpha_a \hat{f}$ vanishes on all of $\mathbb{Z}_d \setminus \widehat{S}$, so $\widehat{u_a}$ has at least $Z(\hat{f}) \ge sm$ zeros by (2). Hence, for every $a \in \{1, \dots, r\}$,
$$L_a + s m \le d - 1. \tag{4}$$
Moreover, summing $L_a$ over $a = 1, \dots, r$ gives
$$\sum_{a=1}^r L_a = 2 \sum_{a=1}^r |G_a| + \sum_{a=1}^r |\widetilde{C}_a| = d + \sum_{a=1}^r |G_a| \ge d + r m,$$
so by the pigeonhole principle,
$$\max_{1 \le a \le r} L_a \ge \frac{d + r m}{r} = \frac{d}{r} + m. \tag{5}$$

**Step 4 (Case analysis on $(r, s)$).**
We split into four exhaustive cases for integers $r \ge 2$ and $s \ge 2$:

1. **Case $r = 2$, $s \ge 2$**: By (5), $\max_a L_a \ge \frac{d}{2} + m$. Substituting into (4) with $s \ge 2$ gives
   $$\frac{d}{2} + m + 2m \le d - 1 \iff 3m \le \frac{d}{2} - 1 \iff 6m \le d - 2.$$

2. **Case $r \ge 3$, $s = 2$**: By time-frequency duality (swapping $(f, h)$ with $(\hat{f}, \hat{h})$, which interchanges $r$ and $s$), Case 1 applies directly and gives $6m \le d - 2$.

3. **Case $r = 3$, $s = 3$**: By (5), $\max_a L_a \ge \frac{d}{3} + m$. Substituting into (4) with $s = 3$ gives
   $$\frac{d}{3} + m + 3m \le d - 1 \iff 4m \le \frac{2d}{3} - 1 \iff 12m \le 2d - 3.$$
   Because $12m$ is even and $2d - 3$ is odd, this forces $12m \le 2d - 4$, i.e. $6m \le d - 2$.

4. **Case $r \ge 3, s \ge 4$ or $r \ge 4, s \ge 3$**: By time-frequency duality, assume without loss of generality that $r \ge 3$ and $s \ge 4$. Substituting (3) ($L_1 \ge 2m + 1$) and $s \ge 4$ into (4) yields
   $$(2m + 1) + 4m \le d - 1 \iff 6m \le d - 2.$$

In every case we obtain $m \le \frac{d - 2}{6}$, contradicting $m > \frac{d - 2}{6}$. $\blacksquare$

---

### Corollaries of Theorem 1

**Corollary 1 (Single-Window and Weak Two-Window STFT Phase Retrieval).**
*Let $d \ge 2$ be an integer and let $m \in \mathbb{N}_0$ satisfy $m > \frac{d - 2}{6}$.*
1. *(Single-window sufficient support condition)* *Every window $g \in \mathbb{C}^d$ satisfying $\mathrm{Cross}(m) \subseteq \mathrm{supp}(V_g g)$ does STFT phase retrieval.*
   *(Proof: By the ambiguity identity $\mathcal{F}|V_g f|^2(l, -k) = d \cdot V_f f(k, l) \cdot \overline{V_g g(k, l)}$ (cf. Bartusel 2026, Lemma 2.2(a), where the identity is printed without the complex conjugate on $V_g g$; with the present conventions the conjugate is required, and supports are unaffected), $|V_g h| = |V_g f|$ implies $V_h h(k, l) = V_f f(k, l)$ for all $(k, l) \in \mathrm{supp}(V_g g) \supseteq \mathrm{Cross}(m)$, so Theorem 1 gives $h \in \mathbb{T} f$.)*
2. *(Weak two-window STFT phase retrieval)* *Every window $g \in \mathbb{C}^d$ satisfying $\{-m, \dots, m\} \times \mathbb{Z}_d \subseteq \mathrm{supp}(V_g g)$ yields a pair $(g, \hat{g})$ that does (weak) two-window STFT phase retrieval (i.e. $|V_g h| = |V_g f|$ and $|V_{\hat{g}} h| = |V_{\hat{g}} f|$ jointly imply $h \in \mathbb{T} f$).*
   *(Proof: By Lemma 2.2(c), $\mathrm{supp}(V_{\hat{g}}\hat{g}) \supseteq \mathbb{Z}_d \times \{-m, \dots, m\}$, so the combined measurements determine $V_f f$ on $\mathrm{Cross}(m)$, and Theorem 1 applies.)*
3. *(Zero-hole cardinality)* *For $d \ge 6$ and $m = \lfloor (d - 2)/6 \rfloor + 1 \le \frac{d + 4}{6}$, we have $0 < m < \frac{d - 1}{2}$, so $\mathrm{Cross}(m)$ is a proper subset of $\mathbb{Z}_d^2$ whose complement $M_d(m)$ has cardinality*
   $$|M_d(m)| = (d - 2m - 1)^2 \ge \left(\frac{2d - 7}{3}\right)^2 \simeq \frac{4}{9} d^2 \approx 44.4\% \text{ of } \mathbb{Z}_d^2,$$
   *for **all** dimensions $d \ge 6$ (improving Bartusel's $\frac{1}{9} d^2$ general bound by a factor of $4$ and Bartusel's $\frac{1}{4} d^2$ prime bound by a factor of $\frac{16}{9}$). (Note: as in Bartusel 2026, constructing explicit windows $g \in \mathbb{C}^d$ whose ambiguity function realizes an arbitrarily large square hole remains open.)*

In particular, for $m = 1$, Theorem 1 immediately proves that $\mathrm{Cross}(1)$ is injective for all $d \in \{2, 3, 4, 5, 6, 7\}$ (since $1 > \frac{7 - 2}{6} = \frac{5}{6}$).

---

## 3. Explicit Counterexample Family in Composite Dimensions

**Theorem 2 (Composite Obstruction for $\mathrm{Cross}(m)$).**
*Let $m \in \mathbb{N}$ ($m \ge 1$) and suppose $d = a q$ for integers $a \ge m + 1$ and $q \ge 2m + 2$. Then $\mathrm{Cross}(m)$ is **not** injective: there exist $f, h \in \mathbb{C}^d$ with $h \notin \mathbb{T} f$ and $V_h h\vert_{\mathrm{Cross}(m)} = V_f f\vert_{\mathrm{Cross}(m)}$.*

**Proof.**
Define two $q$-periodic signals $f_A, f_B \in \mathbb{C}^d$ by
$$(f_A)_j := \begin{cases} 1, & j \equiv 0 \pmod q, \\ 0, & \text{otherwise}, \end{cases} \qquad (f_B)_j := \begin{cases} i, & j \equiv m+1 \text{ or } j \equiv q - (m+1) \pmod q, \\ 0, & \text{otherwise}. \end{cases}$$
(If $q = 2m + 2$, the two residues $m+1$ and $q-(m+1)$ coincide, so $(f_B)_j = i$ for $j \equiv m+1 \pmod q$.) Set
$$f := f_A + f_B, \qquad h := f_A - f_B.$$

1. **Non-triviality ($h \notin \mathbb{T} f$)**: Since $0 \not\equiv \pm(m+1) \pmod q$ (as $q \ge 2m + 2 > m + 1$), $f_A$ and $f_B$ have disjoint nonempty supports. At $j = 0$, $h_0 / f_0 = 1$, whereas at $j = m + 1$, $h_{m+1} / f_{m+1} = -1$. Hence $h \notin \mathbb{T} f$.

2. **Time-domain agreement ($\{-m, \dots, m\} \times \mathbb{Z}_d$)**: Since $f_A$ and $f_B$ have disjoint supports, $|h_j|^2 = |f_j|^2$ for all $j \in \mathbb{Z}_d$. Moreover, the cyclic distance in $\mathbb{Z}_q$ between $0$ and $\{m+1, q-(m+1)\}$ is $m + 1 > m$, so for every $j \in \mathbb{Z}_d$ and every $k \in \{-m, \dots, m\}$, the pair $(j, j-k)$ cannot have one index in $\mathrm{supp}(f_A)$ and the other in $\mathrm{supp}(f_B)$. Thus
   $$h_j \overline{h_{j-k}} = (f_A)_j \overline{(f_A)_{j-k}} + (f_B)_j \overline{(f_B)_{j-k}} = f_j \overline{f_{j-k}} \qquad \forall j \in \mathbb{Z}_d, \ \forall k \in \{-m, \dots, m\}.$$
   Taking the 1D DFT in $j$ yields $V_h h(k, l) = V_f f(k, l)$ for all $k \in \{-m, \dots, m\}$ and $l \in \mathbb{Z}_d$.

3. **Frequency-domain agreement ($\mathbb{Z}_d \times \{-m, \dots, m\}$)**: Both $f_A$ and $f_B$ are $q$-periodic on $\mathbb{Z}_{aq}$, so their DFTs vanish outside the subgroup $a\mathbb{Z}_d$. Because $a \ge m + 1$, no two distinct elements of $a\mathbb{Z}_d$ have cyclic distance $\le m$, so
   $$\hat{h}_l \overline{\hat{h}_{l-k}} = 0 = \hat{f}_l \overline{\hat{f}_{l-k}} \qquad \forall l \in \mathbb{Z}_d, \ \forall k \in \{-m, \dots, m\} \setminus \{0\}.$$
   Finally, for $k = 0$: $f_A$ is real and even ($(f_A)_{-j} = (f_A)_j$), so $\widehat{f_A}_l \in \mathbb{R}$ for all $l \in \mathbb{Z}_d$; $f_B$ is purely imaginary and even ($(f_B)_{-j} = (f_B)_j$), so $\widehat{f_B}_l \in i\mathbb{R}$ for all $l \in \mathbb{Z}_d$. Therefore
   $$\hat{h}_l = \widehat{f_A}_l - \widehat{f_B}_l = \overline{\widehat{f_A}_l + \widehat{f_B}_l} = \overline{\hat{f}_l} \implies |\hat{h}_l|^2 = |\hat{f}_l|^2 \qquad \forall l \in \mathbb{Z}_d.$$
   By time-frequency duality, $V_h h(k, l) = V_f f(k, l)$ for all $k \in \mathbb{Z}_d$ and $l \in \{-m, \dots, m\}$. $\blacksquare$

---

**Corollary 2 (Near-Complete Classification of $\mathrm{Cross}(1)$ in Composite Dimensions).**
- For $d \in \{2, 3, 4, 5, 6, 7\}$, $\mathrm{Cross}(1)$ is **injective** (Theorem 1).
- For **every composite $d \ge 8$ except possibly $d = 9$**, $\mathrm{Cross}(1)$ is **non-injective** (Theorem 2).
  *Proof*: Let $p$ be the smallest prime factor of composite $d \ge 8$ ($d \neq 9$), and set $a = p \ge 2$, $q = d/p \ge p$. If $p = 2$, $q = d/2 \ge 4$; if $p = 3$ and $d \neq 9$, $d \ge 12$ so $q \ge 4$; if $p \ge 5$, $q \ge p \ge 5 \ge 4$. Hence Theorem 2 applies with $m = 1$. $\blacksquare$
- Theorem 1 is **exact** at $d \in \{8, 10, 12\}$ ($m = 1$ fails by Theorem 2 with $(a, q) = (2, 4), (2, 5), (2, 6)$, and $m = 2 > \frac{d-2}{6}$ succeeds by Theorem 1) and at $d = 18$ ($m = 2$ fails by Theorem 2 with $a = 3, q = 6$, $m = 3 > \frac{16}{6}$ succeeds by Theorem 1). These are the only dimensions in which Theorem 2 applies with $m = \lfloor (d-2)/6 \rfloor \ge 1$, the largest $m$ not covered by Theorem 1.
  *Proof*: Let $m = \lfloor (d-2)/6 \rfloor \ge 1$, so that $d \le 6m + 7$. Theorem 2 requires $d = aq \ge (m+1)(2m+2) = 2(m+1)^2$, hence $2(m+1)^2 \le 6m + 7$, i.e. $2m^2 - 2m - 5 \le 0$, which forces $m \le 2$. For $m = 1$ ($8 \le d \le 13$), a factorization $d = aq$ with $a \ge 2$, $q \ge 4$ exists exactly for $d \in \{8, 10, 12\}$; for $m = 2$ ($14 \le d \le 19$), one with $a \ge 3$, $q \ge 6$ exists only for $d = 18$. $\blacksquare$

---

**Corollary 3 (Weak versus Strong Two-Window Phase Retrieval).**
*Let $d \ge 2$, let $m \in \mathbb{N}$ with $m < \frac{d-1}{2}$, and let $g \in \mathbb{C}^d$ satisfy $\mathrm{supp}(V_g g) = \{-m, \dots, m\} \times \mathbb{Z}_d$. (Such windows exist, e.g. $g_j = 2^j$ for $0 \le j \le m$ and $g_j = 0$ otherwise (Bartusel 2026, Example 2.9); the proof given there does not use the assumptions $d \ge 6$ and $m > m^\ast$ made in that example, where $m^\ast = \frac{d-1}{4}$ for prime $d$ and $m^\ast = \frac{d-1}{3}$ otherwise, as in Bartusel 2026, Theorem 2.6.) Then $(g, \hat{g})$ does weak two-window phase retrieval if and only if $\mathrm{Cross}(m)$ is injective. In particular:*
1. *if $d$ is prime and $\frac{d-2}{6} < m \le \frac{d-1}{4}$, then $(g, \hat{g})$ does weak, but not strong, two-window phase retrieval;*
2. *if $d = aq$ with $a \ge m + 1$ and $q \ge 2m + 2$, then $(g, \hat{g})$ does not do weak two-window phase retrieval.*

*Proof*: Since the two-dimensional DFT is invertible, the ambiguity identity shows that $|V_g h| = |V_g f|$ holds if and only if $V_h h \cdot \overline{V_g g} = V_f f \cdot \overline{V_g g}$, i.e. if and only if $V_h h = V_f f$ on $\mathrm{supp}(V_g g) = \{-m, \dots, m\} \times \mathbb{Z}_d$. By time-frequency duality, $\mathrm{supp}(V_{\hat{g}} \hat{g}) = \mathbb{Z}_d \times \{-m, \dots, m\}$, so likewise $|V_{\hat{g}} h| = |V_{\hat{g}} f|$ if and only if $V_h h = V_f f$ on $\mathbb{Z}_d \times \{-m, \dots, m\}$. Hence the combined measurements of $f$ and $h$ coincide if and only if $V_h h = V_f f$ on $\mathrm{Cross}(m)$. Part 1 follows from Theorem 1 together with Bartusel 2026, Corollary 2.8, and part 2 from Theorem 2. $\blacksquare$
