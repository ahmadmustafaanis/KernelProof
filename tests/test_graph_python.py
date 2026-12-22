"""Graph lowering tests. Source strings are data, never executed."""
import unittest

from kernelproof.graph import (
    Graph, KEEP, MATRIX, ROW, binary, evaluate, input_at, literal, reduce_sum, reductions, unary,
)
from kernelproof.graph_python import parse
from kernelproof.ir import Unsupported


class TorchGraphTests(unittest.TestCase):
    def test_dependent_broadcast_and_renaming(self):
        g = parse('''
def residual(query, target):
    delta = torch.sub(query, target)
    center = torch.mean(input=delta, dim=-1, keepdim=True)
    shifted = (delta - center) ** 2
    return torch.add(shifted, other=shifted.sum(1, True))
''')
        delta = binary('-', input_at(0), input_at(1))
        center = unary('divN', reduce_sum(delta))
        shifted = unary('square', binary('-', delta, center))
        self.assertEqual(g, Graph('torch', ('query', 'target'), binary('+', shifted, reduce_sum(shifted))))
        self.assertEqual(g.output.shape, MATRIX)
        self.assertEqual(evaluate(g, [[1, 5, 9], [0, 1, 2]], block=8), (27, 18, 27))
        self.assertEqual([x.shape for x in reductions(g.output)], [KEEP, KEEP])
        renamed = parse('''
def unrelated(a, b):
    v = a - b
    z = torch.square(v.sub(v.mean(1, keepdim=True)))
    return z + torch.sum(z, -1, True)
''')
        self.assertEqual(renamed.output, g.output)

    def test_combinations_of_row_results(self):
        g = parse('''
def score(x, y):
    a = torch.nn.functional.relu(torch.mul(-x, y.abs()))
    b = torch.abs(y.relu()).square()
    return 3 * a.sum(dim=-1) - torch.mean(b, 1, False).neg()
''')
        x, y = input_at(0), input_at(1)
        a = unary('relu', binary('*', unary('neg', x), unary('abs', y)))
        b = unary('square', unary('abs', unary('relu', y)))
        expected = binary('-', binary('*', literal(3), reduce_sum(a, False)),
                          unary('neg', unary('divN', reduce_sum(b, False))))
        self.assertEqual(g.output, expected)
        self.assertEqual(g.output.shape, ROW)
        self.assertEqual(evaluate(g, [[-3, 1], [-1, 2]], block=8), (11,))

    def test_positional_inputs_and_shared_subexpressions(self):
        g = parse('''
def mix(a,b,c,d,e,f,g,h):
    z = torch.relu(h.mul(2).add(a)).sum(1)
    return z*z + z
''')
        z = reduce_sum(unary('relu', binary('+', binary('*', input_at(7), literal(2)), input_at(0))), False)
        self.assertEqual(g.output, binary('+', binary('*', z, z), z))
        self.assertEqual(reductions(g.output), (z,))

    def reject_expressions(self, *expressions):
        for expr in expressions:
            with self.subTest(expr=expr), self.assertRaises(Unsupported):
                parse(f'def ref(x, y): return {expr}')

    def test_shapes_and_axes(self):
        self.reject_expressions(
            'x.sum()', 'x.sum(0)', 'x.sum(-2)', 'x.sum(True)', 'x.sum(1.0)', 'x.sum(y)',
            'x.mean(dim=1, keepdim=1)', 'x.sum(1, True)', 'x.sum(1) + y',
            'x.mean(1) * y.sum(1, True)', 'x.sum(1).sum(1)', 'x.mean(1, True).mean(1)',
            'torch.sum(3, dim=1)', 'torch.add(1, x)', '(2).square() + x', '2 * 4')

    def test_calls_and_unmodeled_effects(self):
        self.reject_expressions(
            'x.sum(1, dim=-1)', 'torch.mean(x, 1, True, keepdim=False)', 'x.mean(1, False, 0)',
            'x.sum(dim=1, dim=1)', 'x.sum(1, dtype=y)', 'torch.sum(x, 1, out=y)', 'x.sum(**y)',
            'torch.add(*x, y)', 'x.sub(y, alpha=2)', 'x.mul()', 'x.relu(y)', 'x.relu_()',
            'torch.nn.functional.relu(x, inplace=True)', 'torch.nn.functional.abs(x)',
            'torch.functional.relu(x)', 'y.nn.functional.relu(x)', 'x.data.abs()',
            'abs(x)', 'unknown.square()', 'x[0]', 'x ** 3', 'x ** 2.0', 'x / y', 'x @ y',
            'x + 32768', 'x + True', 'x + 1.0', 'x + (z := y)')

    def test_all_statements_checked_even_if_unused(self):
        for stmt in ('z = x.add_(y)', 'x.zero_()', 'x += y', 'x[0] = y', 'x.data = y',
                     'x = y', 'a = b = y', 'a, b = x', 'z = y; z = x', 'z = later; later = y',
                     'torch = x', 'tl = y', '__debug__ = y', 'z = x + y.mean(1)', 'return y'):
            with self.subTest(stmt=stmt), self.assertRaises(Unsupported):
                parse(f'def ref(x, y):\n    {stmt}\n    return x')

    def test_source_and_expansion_limits(self):
        for src in ('bad source', 'def f(): return 1', 'def f(a,b,c,d,e,f,g,h,i): return a',
                    'def f(torch): return torch', 'def f(x: int): return x', 'def f(x): pass',
                    '@wrapper\ndef f(x): return x', 'def f(x): return', 'def f(x): return x' + ' ' * 12000,
                    'def f(x): return ' + '-' * 600 + 'x', 'def f(x): return x' + '.square()' * 8,
                    'def f(x): return ' + ' + '.join(f'(x + {i}).sum(1)' for i in range(7))):
            with self.subTest(prefix=src[:80]), self.assertRaises(Unsupported):
                parse(src)
