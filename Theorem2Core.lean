/-
  Formal Lean 4 verification of the arithmetic/combinatorial core of
  Theorem 2 and Corollary 2:

  1. Time-domain separation in Theorem 2:
     For any m : Nat (in particular m >= 1) and q >= 2*m + 2,
     both r = m+1 and r = q-(m+1) satisfy 0 <= r <= q and have cyclic distance mod q from 0 >= m+1 > m.

  2. Frequency-domain separation in Theorem 2:
     For a >= m + 1 and d = a * q, any two distinct multiples a*i, a*j (i, j < q, i != j)
     have cyclic distance mod d >= a >= m + 1.

  3. Composite factorization in Corollary 2:
     Every composite integer d >= 8 with d != 9 can be factored as d = a' * q'
     with a' >= 2 and q' >= 4.

  Zero sorry, zero custom axioms.
-/

def cyclicDistZero (q r : Nat) : Nat :=
  min r (q - r)

theorem theorem2_time_separation (m q : Nat) (hq : q ≥ 2 * m + 2) :
    cyclicDistZero q (m + 1) ≥ m + 1 ∧ cyclicDistZero q (q - (m + 1)) ≥ m + 1 := by
  unfold cyclicDistZero
  constructor <;> omega

theorem theorem2_non_proportional (m q : Nat) (hq : q ≥ 2 * m + 2) :
    (m + 1) % q ≠ 0 := by
  have h1 : m + 1 < q := by omega
  rw [Nat.mod_eq_of_lt h1]
  omega

theorem theorem2_freq_separation_ordered (m a q i j : Nat)
    (ha : a ≥ m + 1) (hij : i < j) (hj : j < q) :
    min (a * j - a * i) (a * q - (a * j - a * i)) ≥ m + 1 := by
  have hdiff1 : a * j - a * i = a * (j - i) := (Nat.mul_sub_left_distrib a j i).symm
  have hge1 : j - i ≥ 1 := by omega
  have hb1 : a * (j - i) ≥ a := by
    calc a * (j - i) ≥ a * 1 := Nat.mul_le_mul_left a hge1
      _ = a := Nat.mul_one a
  have hdiff2 : a * q - (a * j - a * i) = a * (q - (j - i)) := by
    rw [hdiff1, ← Nat.mul_sub_left_distrib]
  have hge2 : q - (j - i) ≥ 1 := by omega
  have hb2 : a * (q - (j - i)) ≥ a := by
    calc a * (q - (j - i)) ≥ a * 1 := Nat.mul_le_mul_left a hge2
      _ = a := Nat.mul_one a
  omega

theorem theorem2_freq_separation (m a q i j : Nat)
    (ha : a ≥ m + 1) (hi : i < q) (hj : j < q) (hne : i ≠ j) :
    (if a * i ≤ a * j
     then min (a * j - a * i) (a * q - (a * j - a * i))
     else min (a * i - a * j) (a * q - (a * i - a * j))) ≥ m + 1 := by
  rcases Nat.lt_or_gt_of_ne hne with hij | hji
  · have hle : a * i ≤ a * j := Nat.mul_le_mul_left a (Nat.le_of_lt hij)
    simp only [hle, ↓reduceIte]
    exact theorem2_freq_separation_ordered m a q i j ha hij hj
  · have hgt : a * j < a * i := Nat.mul_lt_mul_of_pos_left hji (by omega)
    have hnle : ¬ (a * i ≤ a * j) := Nat.not_le_of_gt hgt
    simp only [hnle, ↓reduceIte]
    exact theorem2_freq_separation_ordered m a q j i ha hji hi

/-- Corollary 2 factorization: every composite d >= 8 with d != 9 has a' >= 2, q' >= 4, d = a' * q'. -/
theorem corollary2_composite_factorization (d a b : Nat)
    (hd8 : d ≥ 8) (hd9 : d ≠ 9) (ha : a ≥ 2) (hb : b ≥ 2) (hprod : d = a * b) :
    ∃ a' q' : Nat, d = a' * q' ∧ a' ≥ 2 ∧ q' ≥ 4 := by
  by_cases hb4 : b ≥ 4
  · exact ⟨a, b, hprod, ha, hb4⟩
  · by_cases ha4 : a ≥ 4
    · exact ⟨b, a, by rw [hprod, Nat.mul_comm], hb, ha4⟩
    · have : a = 2 ∨ a = 3 := by omega
      have : b = 2 ∨ b = 3 := by omega
      rcases ‹a = 2 ∨ a = 3› with rfl | rfl <;> rcases ‹b = 2 ∨ b = 3› with rfl | rfl <;> omega

#print axioms theorem2_time_separation
#print axioms theorem2_non_proportional
#print axioms theorem2_freq_separation
#print axioms corollary2_composite_factorization
