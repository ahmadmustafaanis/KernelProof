import Std
set_option autoImplicit false
set_option warningAsError true
set_option linter.unusedSectionVars false
open Lean.Grind
variable {R : Type} [Field R]

-- Logical row reduction versus a full tile, accumulated in reverse order.
def rowSum (f : Nat → R) : Nat → R
  | 0 => 0
  | k+1 => rowSum f k + f k

def tileSum (f : Nat → R) : Nat → R
  | 0 => 0
  | k+1 => f k + tileSum f k

theorem padding (f : Nat → R) (n b : Nat) (h : n ≤ b) :
    tileSum (fun j => if j < n then f j else 0) b = rowSum f n := by
  have same : ∀ k, k ≤ n → tileSum (fun j => if j < n then f j else 0) k = rowSum f k := by
    intro k
    induction k with
    | zero => intro; rfl
    | succ k ih =>
      intro hk
      rw [tileSum, rowSum, ih (by omega), ite_eq_left (by omega)]
      grind
  induction h with
  | refl => exact same n (by omega)
  | @step b h ih =>
    rw [tileSum, ih, ite_eq_right (Nat.not_lt_of_ge h)]
    grind

def addr (n p j : Nat) := p*n+j

theorem before (n p q j : Nat) (hp : p < q) (hj : j < n) : addr n p j < q*n := by
  have h := Nat.mul_le_mul_right n hp
  rw [Nat.succ_mul] at h
  unfold addr
  omega

theorem unique (n p q i j : Nat) (hi : i < n) (hj : j < n)
    (eq : addr n p i = addr n q j) : p = q ∧ i = j := by
  have h : p = q := by
    by_cases ne : p = q
    · exact ne
    rcases Nat.lt_or_gt_of_ne ne with lt | gt
    · have := before n p q i lt hi
      unfold addr at *
      omega
    · have := before n q p j gt hj
      unfold addr at *
      omega
  subst q
  unfold addr at eq
  omega

theorem safety (m n p j : Nat) (hp : p < m) (hj : j < 128)
    (_shape : 0 < n ∧ n ≤ 128) (bound : m*n + 128 ≤ 2147483648)  :
    addr n p j < 2147483648 ∧ (j < n → addr n p j < m*n ∧ j < n) := by
  have := Nat.mul_le_mul_right n (Nat.le_of_lt hp)
  constructor
  · unfold addr
    omega
  · intro ha
    exact ⟨before n p m j hp (by omega), by omega⟩

def element (v : R) : R := v * v
def refReduce (x : Nat → R) (n p : Nat) : R :=
  rowSum (fun j => element (x (p*n+j))) n
def load (x : Nat → R) (n p j : Nat) : R := if j < n then x (addr n p j) else 0
def kernelReduce (x : Nat → R) (n p : Nat) : R :=
  tileSum (fun j => element (load x n p j)) 128

theorem reduced (x : Nat → R) (n p : Nat) (shape : 0 < n ∧ n ≤ 128)  :
    kernelReduce x n p = refReduce x n p := by
  unfold kernelReduce refReduce
  rw [← padding _ n 128 shape.2]
  apply congrArg (fun f => tileSum f 128)
  funext j
  unfold element load addr
  split <;> grind

def count : Nat → R
  | 0 => 0
  | k+1 => count k + 1
-- Sqrt is a shared primitive; no axiom for RMSNorm, reductions, or rsqrt.
def spec (x w : Nat → R) (root : R → R) (n p j : Nat) : R :=
  ((x (p*n+j)) / (root (((refReduce x n p) / count n) + (1 / 100000)))) * w j
def stored (x w : Nat → R) (root : R → R) (n p j : Nat) : R :=
  ((load x n p j) * (1 / (root (((kernelReduce x n p) / count n) + (1 / 100000))))) * w j

theorem correct (x w : Nat → R) (root : R → R) (m n p j : Nat)
    (hp : p < m) (hj : j < n) (shape : 0 < n ∧ n ≤ 128)  :
    ∃ q k, q < m ∧ k < 128 ∧ (k < n) ∧ addr n q k = p*n+j ∧
      stored x w root n q k = spec x w root n p j ∧
      ∀ u v, u < m → v < 128 → (v < n) → addr n u v = p*n+j → u = q ∧ v = k := by
  refine ⟨p, j, hp, by omega, by omega, rfl, ?_, ?_⟩
  · unfold stored spec
    rw [reduced x n p shape ]
    unfold load addr
    rw [ite_eq_left (show j < n from by omega)]

    all_goals grind
  · intro u v _ hv ha e
    exact unique n u p v j (by omega) hj e

#print axioms safety
#print axioms correct
