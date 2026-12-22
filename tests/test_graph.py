"""The proof generator knows scalar operations and folds, not these formulas."""
from unittest import TestCase
from kernelproof import graph as g
from kernelproof.graph_proof import certificate
from kernelproof.checker import prove
from kernelproof.ir import Unsupported


def plus(a, b): return g.binary('+', a, b)
def sub(a, b): return g.binary('-', a, b)
def mul(a, b): return g.binary('*', a, b)
def sq(a): return g.unary('square', a)
def total(a): return g.reduce_sum(a, False)
def mean(a): return g.unary('divN', g.reduce_sum(a))
def mask(a): return g.unary('mask', a)

x, y = g.input_at(0), g.input_at(1)


def make(output, lang='torch'):
    args = ('x', 'y')
    if lang == 'torch':
        return g.Graph(lang, args, output)
    reads = tuple(g.Access(i, 'cell', 'live') for i in range(2))
    addr = ('cell', 'live') if output.shape == g.MATRIX else ('row', 'owner')
    return g.Graph(lang, args, output, reads, g.Access(2, *addr))


class GraphTests(TestCase):
    def test_moments(self):
        left = make(total(sq(sub(x, y))))
        expanded = sub(plus(total(sq(x)), total(sq(y))), mul(g.literal(2), total(mul(x, y))))
        for lang in ('triton', 'cuda'):
            right = make(expanded, lang)
            self.assertIsNone(g.witness(left, right, 32, None))
            src = certificate(left, right, 32)
            self.assertIn('def physical2', src)
            self.assertIn('def logical0', src)
            self.assertIn('theorem correct', src)
            self.assertIsNone(prove(src))
            self.assertIn('coverage m n p', src)
            # Corrupt one of the emitted induction claims, not the input AST.
            wrong = src.replace('have expand (k : Nat) : rowSum', 'have expand (k : Nat) : 1 + rowSum', 1)
            self.assertNotEqual(src, wrong)
            self.assertIsNotNone(prove(wrong))

    def test_centered_second_stage(self):
        ref = make(total(sq(sub(x, mean(x)))))
        transformed = sub(total(sq(x)), g.unary('divN', sq(total(x))))
        for lang in ('triton', 'cuda'):
            impl = make(transformed, lang)
            self.assertIsNone(prove(certificate(ref, impl)))
            self.assertEqual(g.evaluate(ref, [[1, 2, 3], [9, 8, 7]], 8), (2,))
        self.assertIsNone(prove(certificate(ref, make(total(mask(sq(sub(x,mean(x))))), 'triton'))))

    def test_broadcast_and_nonlinear_atoms(self):
        body = g.unary('relu', mul(x,y))
        result = sub(body, mean(body))
        ref = make(result)
        for lang in ('triton', 'cuda'):
            self.assertIsNone(prove(certificate(ref, make(result,lang), 64, 37)))

    def test_constants_need_a_tail_rule(self):
        body = sq(plus(x, g.literal(1)))
        ref, wrong = make(total(body)), make(total(body), 'triton')
        witness = g.witness(ref, wrong, 32, 3)
        self.assertEqual((witness['expected'], witness['actual']), ('3','32'))
        self.assertIsNotNone(prove(certificate(ref, wrong, 32, 3)))
        self.assertIsNone(prove(certificate(ref, wrong, 32, 32)))
        self.assertIsNone(prove(certificate(ref, make(total(mask(body)), 'triton'), 32)))

    def test_no_proof_by_sampling(self):
        # All deterministic probes are in [-8,8]. This extra term vanishes
        # on that entire set but not at 9. Lean must still reject it.
        term = x
        for i in range(1, 9):
            term = mul(term, sub(sq(x), g.literal(i*i)))
        ref, impl = make(total(x)), make(total(plus(x,term)), 'triton')
        self.assertIsNone(g.witness(ref, impl, 32, None))
        with self.assertRaises(Unsupported):  # expansion budget, never success
            certificate(ref, impl, 32)
        bad = make(total(plus(x, mul(x,y))), 'triton')
        self.assertIsNotNone(prove(certificate(ref, bad)))

    def test_bad_effects(self):
        for bad in [g.Access(0, 'row', 'live'), g.Access(2, 'cell', 'live'), g.Access(0, 'cell', 'owner')]:
            with self.assertRaises(Unsupported):
                g.Graph('triton', ('x','y'), total(x), (bad,), g.Access(2, 'row', 'owner'))
        with self.assertRaises(Unsupported):
            g.Graph('cuda', ('x','y'), total(x), (), g.Access(2, 'row', 'owner'))
        with self.assertRaises(Unsupported):
            plus(x, total(y))
