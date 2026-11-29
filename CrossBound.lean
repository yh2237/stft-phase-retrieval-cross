/-
  Formal Lean 4 verification of the combinatorial/arithmetic core of Theorem 1
  (Step 4 case analysis on (r, s)):

  For any natural numbers d, m, r, s, L, L' with r >= 2, s >= 2
  (m >= 1 and d >= 2 are not required as explicit hypotheses), if the cyclic block-length bounds
    (1) max_L * r >= d + r * m   and  max_L >= 2 * m + 1  and  max_L + s * m <= d - 1
    (2) max_L' * s >= d + s * m  and  max_L' >= 2 * m + 1 and  max_L' + r * m <= d - 1
  hold simultaneously, then 6 * m <= d - 2 (equivalently, 6 * m + 2 <= d).

  Zero sorry, zero custom axioms.
-/

theorem cross_m_combinatorial_core
    (d m r s L L' : Nat)
    (hr : r ≥ 2) (hs : s ≥ 2)
    (hL_avg : L * r ≥ d + r * m)
    (hL_min : L ≥ 2 * m + 1)
    (hL_ub  : L + s * m + 1 ≤ d)
    (hL'_avg : L' * s ≥ d + s * m)
    (hL'_min : L' ≥ 2 * m + 1)
    (hL'_ub  : L' + r * m + 1 ≤ d) :
    6 * m + 2 ≤ d := by
  by_cases hr2 : r = 2
  · -- Case 1: r = 2, s >= 2
    subst hr2
    have hsm : 2 * m ≤ s * m := Nat.mul_le_mul_right m hs
    omega
  · by_cases hs2 : s = 2
    · -- Case 2: r >= 3, s = 2 (dual of Case 1)
      subst hs2
      have hrm : 2 * m ≤ r * m := Nat.mul_le_mul_right m hr
      omega
    · -- Now r >= 3 and s >= 3
      by_cases hr3 : r = 3
      · by_cases hs3 : s = 3
        · -- Case 3: r = 3, s = 3
          subst hr3
          subst hs3
          omega
        · -- Case 4a: r = 3, s >= 4
          have hs4 : s ≥ 4 := by omega
          have hsm : 4 * m ≤ s * m := Nat.mul_le_mul_right m hs4
          omega
      · -- Case 4b: r >= 4, s >= 3
        have hr4 : r ≥ 4 := by omega
        have hrm : 4 * m ≤ r * m := Nat.mul_le_mul_right m hr4
        omega

#print axioms cross_m_combinatorial_core
