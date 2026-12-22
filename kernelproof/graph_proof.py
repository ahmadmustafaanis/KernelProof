"""Emit graph-specific fold identities. Every proposed identity is checked in Lean."""
from . import graph, rows
from .ir import Schedule, require


def geometry(impl, block, width):
    require(type(block) is int and block in (32, 64, 128, 256, 512, 1024), 'invalid block')
    require(width is None or type(width) is int and 1 <= width <= block, 'invalid width')
    order = Schedule.TILE if impl.backend == 'triton' else Schedule.SERIAL_N
    prefix, marker, _ = rows.row_template('', order, block).partition('def element ')
    require(marker, 'missing row layout')
    source = prefix + rows.template('row_layout')
    return (source.replace('@B@', str(block)).replace('@ACTIVE@', 'j < n')
            .replace('@STORE@', 'k < n').replace('@OTHER@', 'v < n')
            .replace('@WIDTH@', f'(_width : n = {width})' if width else ''))


class Emitter:
    def __init__(self, program, prefix):
        self.program = program
        self.sums = {s: f'{prefix}{i}' for i, s in enumerate(graph.reductions(program.output))}
        self.tiled = program.backend == 'triton'

    def expression(self, x, logical=False):
        """Print original semantics. Logical mode removes only inactive-lane guards."""
        if x.op == 'input':
            index = '(p*n+_j)' if logical or self.program.backend == 'torch' else '(addr n p _j)'
            value = f'(xs {x.value} {index})'
            return f'(if _j < n then {value} else 0)' if self.tiled and not logical else value
        if x.op == 'int':
            return f'({x.value} : R)'
        if x.op == 'sum':
            return f'({self.sums[x]} xs n p)'
        a = self.expression(x.args[0], logical)
        if x.op == 'mask':
            return a if logical else f'(if _j < n then {a} else 0)'
        if x.op == 'neg':
            return f'(-{a})'
        if x.op == 'divN':
            return f'({a} / count n)'
        if x.op in ('relu', 'abs'):
            fn = 'positivePart' if x.op == 'relu' else 'magnitude'
            return f'({fn} {a})'
        require(x.op in ('+', '-', '*'), 'unknown graph operator')
        return f'({a} {x.op} {self.expression(x.args[1], logical)})'

    def terms(self, x):
        """Propose a sum of row coefficients times sorted lane monomials."""
        if x.shape != graph.MATRIX:
            return [(self.expression(x, True), ())]
        if x.op in ('input', 'relu', 'abs'):
            return [('1', (self.expression(x, True),))]
        a = self.terms(x.args[0])
        if x.op == 'mask':
            return a
        if x.op == 'neg':
            return [(f'(-{c})', vs) for c, vs in a]
        if x.op == 'divN':
            return [(f'({c} / count n)', vs) for c, vs in a]
        b = self.terms(x.args[1])
        if x.op == '*':
            require(len(a)*len(b) <= 32, 'moment expansion exceeds 32 products per sum')
            return [(d if c == '1' else c if d == '1' else f'({c} * {d})', tuple(sorted(vs+ws)))
                    for c, vs in a for d, ws in b]
        require(len(a)+len(b) <= 32, 'moment expansion exceeds 32 products per sum')
        return a + (b if x.op == '+' else [(f'(-{c})', vs) for c, vs in b])

    def normal(self, x, end):
        result = []
        for c, factors in self.terms(x):
            body = ' * '.join(factors)
            moment = f'(rowSum (fun _j => {body}) {end})' if factors else f'(count {end})'
            result.append(moment if c == '1' else f'({c} * {moment})')
        text = ' + '.join(result)
        require(len(text) <= 8000, 'expanded moment identity too large')
        return text

    def reduction(self, x, name, fixed_full):
        body = x.args[0]
        raw, logical = self.expression(body), self.expression(body, True)
        fold = 'rowSum' if self.program.backend == 'torch' else 'tileSum'
        span = '@B@' if self.tiled else 'n'
        # The body and right-hand side are generated independently. In
        # particular identical normal forms alone are never a proof.
        proof = f'''def {name} (xs : Nat → Nat → R) (n p : Nat) : R :=
  {fold} (fun _j => {raw}) {span}

theorem {name}Eq (xs : Nat → Nat → R) (n p : Nat)
    (_shape : 0 < n ∧ n ≤ @B@) @WIDTH@ :
    {name} xs n p = {self.normal(body, 'n')} := by
  have expand (k : Nat) : rowSum (fun _j => {logical}) k = {self.normal(body, 'k')} := by
    induction k with
    | zero => simp only [rowSum, count] <;> grind
    | succ k ih => simp only [rowSum, count, ih] <;> grind
  unfold {name}
  rw [← expand n]
'''
        if self.tiled:
            proof += '''  rw [← padding _ n @B@ _shape.2]
  apply tileCongr
  intro _j _bound
'''
            if fixed_full:
                proof += '  have live : _j < n := by omega\n  simp only [ite_eq_left live, addr]\n'
            else:
                proof += '''  by_cases live : _j < n
  · simp only [ite_eq_left live, addr]
  · simp only [ite_eq_right live, Semiring.zero_mul, Semiring.mul_zero, positiveZero, magnitudeZero] <;> grind [positivePart, magnitude]
'''
        elif self.program.backend == 'cuda':
            proof += '  rw [serialSum]\n  rfl\n'
        return proof

    def definitions(self, output, fixed_full):
        source = [self.reduction(node, name, fixed_full) for node, name in self.sums.items()]
        source.append(f'def {output} (xs : Nat → Nat → R) (n p _j : Nat) : R :=\n  '
                      + self.expression(self.program.output) + '\n')
        return '\n'.join(source)


SCALAR = '''theorem correct (xs : Nat → Nat → R) (m n p : Nat) (hp : p < m)
    (shape : 0 < n ∧ n ≤ @B@) @WIDTH@ :
    ∃ q t, q < m ∧ t < @B@ ∧ t = 0 ∧ q = p ∧ stored xs n q 0 = spec xs n p 0 ∧
      ∀ u v, u < m → v < @B@ → v = 0 → u = p → u = q ∧ v = t := by
  obtain ⟨q, t, h, ht, e, rfl, one⟩ := (coverage m n p hp shape @ARG@).1
  exact ⟨q, t, h, ht, e, rfl, agreement xs n q 0 shape.1 shape @ARG@, one⟩'''

VECTOR = '''theorem correct (xs : Nat → Nat → R) (m n p j : Nat) (hp : p < m) (hj : j < n)
    (shape : 0 < n ∧ n ≤ @B@) @WIDTH@ :
    ∃ q k, q < m ∧ k < @B@ ∧ k < n ∧ addr n q k = p*n+j ∧
      stored xs n q k = spec xs n p j ∧
      ∀ u v, u < m → v < @B@ → v < n → addr n u v = p*n+j → u = q ∧ v = k := by
  obtain ⟨q, k, h, hk, a, e, one⟩ := (coverage m n p hp shape @ARG@).2 j hj
  obtain ⟨rfl, rfl⟩ := unique n q p k j a hj e
  exact ⟨q, k, h, hk, a, e, agreement xs n q k a shape @ARG@, one⟩'''


CUDA_VECTOR = """theorem correct (xs : Nat → Nat → R) (m n p j : Nat) (hp : p < m) (hj : j < n)
    (shape : 0 < n ∧ n ≤ @B@) @WIDTH@ :
    ∃ q t k, q < m ∧ t < @B@ ∧ t = 0 ∧ k < n ∧ addr n q k = p*n+j ∧
      stored xs n q k = spec xs n p j ∧
      ∀ u a v, u < m → a < @B@ → a = 0 → v < n → addr n u v = p*n+j →
        u = q ∧ a = t ∧ v = k := by
  obtain ⟨q, k, h, _, a, e, one⟩ := (coverage m n p hp shape @ARG@).2 j hj
  obtain ⟨rfl, rfl⟩ := unique n q p k j a hj e
  refine ⟨q, 0, k, h, by decide, rfl, a, e, agreement xs n q k a shape @ARG@, ?_⟩
  intro u t v hu _ ht hv he
  obtain ⟨huq, hvk⟩ := one u v hu (by omega) hv he
  exact ⟨huq, ht, hvk⟩"""


def certificate(ref, impl, block=128, width=None):
    graph.compatible(ref, impl)
    base = geometry(impl, block, width)
    lhs, rhs = Emitter(ref, 'logical'), Emitter(impl, 'physical')
    definitions = lhs.definitions('spec', width == block) + rhs.definitions('stored', width == block)
    require(len(definitions) <= 80000, 'proof expression budget exceeded')
    normalize = ''.join(f', {name}Eq xs n p shape @ARG@' for gen in (lhs, rhs) for name in gen.sums.values())
    congr = '''induction b with
  | zero => rfl
  | succ b ih => rw [tileSum, tileSum, h b (by omega), ih (by intros; apply h; omega)]'''
    if not rhs.tiled:
        congr = '''rw [serialSum, serialSum]
  induction b with
  | zero => rfl
  | succ b ih => rw [rowSum, rowSum, h b (by omega), ih (by intros; apply h; omega)]'''
    vector = VECTOR if rhs.tiled else CUDA_VECTOR
    parts = dict(CONGR=congr, GRAPH=definitions, NORMALIZE=normalize,
                 CORRECT=vector if ref.output.shape == graph.MATRIX else SCALAR,
                 B=str(block), WIDTH=f'(_width : n = {width})' if width else '', ARG='_width' if width else '')
    src = base + '\n' + rows.template('graph')
    for key, part in parts.items():
        src = src.replace('@' + key + '@', part)
    return '\n'.join(line.rstrip() for line in src.splitlines()) + '\n'
