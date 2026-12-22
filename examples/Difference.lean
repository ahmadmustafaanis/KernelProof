import Std
set_option autoImplicit false
set_option warningAsError true
-- Identity kernels need no algebraic operations.
set_option linter.unusedSectionVars false

-- A 1-D launch with grid = ceil(N/BLOCK). A lane performs all its
-- loads and its one store exactly when active, all at addr.
def launched (n p l : Nat) := p < (n + 127) / 128 ∧ l < 128
def addr (p l : Nat) := p * 128 + l
def active (n p l : Nat) := addr p l < n

theorem safety (n p l : Nat) (h : launched n p l) (bound : n ≤ 2147482624) :
    addr p l < 2147483648 ∧ (active n p l → addr p l < n) := by
  unfold launched at h
  unfold active addr
  omega

theorem coverage (n i : Nat) (hi : i < n) :
    ∃ p l, launched n p l ∧ active n p l ∧ addr p l = i ∧
      ∀ q k, launched n q k → active n q k → addr q k = i → q = p ∧ k = l := by
  refine ⟨i / 128, i % 128, ?_⟩
  unfold launched active addr
  refine ⟨⟨by omega, by omega⟩, by omega, by omega, ?_⟩
  intro q k h _ e
  constructor <;> omega

open Lean.Grind
variable {R : Type} [CommRing R]
def spec (xs : Nat → Nat → R) (i : Nat) : R := (((xs 0 i) + (xs 1 i)) * ((xs 0 i) - (xs 1 i)))
def storeValue (xs : Nat → Nat → R) (p l : Nat) : R := (((xs 0 (addr p l)) * (xs 0 (addr p l))) - ((xs 1 (addr p l)) * (xs 1 (addr p l))))

theorem agreement (xs : Nat → Nat → R) (p l : Nat) :
    storeValue xs p l = spec xs (addr p l) := by
  unfold storeValue spec
  grind

theorem correct (xs : Nat → Nat → R) (n i : Nat) (hi : i < n) :
    ∃ p l, launched n p l ∧ active n p l ∧ addr p l = i ∧
      storeValue xs p l = spec xs i ∧
      ∀ q k, launched n q k → active n q k → addr q k = i → q = p ∧ k = l := by
  obtain ⟨p, l, h, a, e, u⟩ := coverage n i hi
  exact ⟨p, l, h, a, e, (agreement xs p l).trans (congrArg (spec xs) e), u⟩
#print axioms safety
#print axioms correct
