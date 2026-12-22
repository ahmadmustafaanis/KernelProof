import unittest

from kernelproof.graph import Access, Graph, binary, evaluate, input_at, literal, reduce_sum, unary
from kernelproof.graph_triton import parse
from kernelproof.ir import Unsupported


ROW = '''@triton.jit
def f(X, Y, Out, N, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    live = c < N
    i = r * N + c
    x = tl.load(X + i, mask=live, other=0.)
    y = tl.load(Y + i, live, 0)
    total = tl.sum((x - y) * (x - y), axis=0)
    tl.store(Out + r, total / N)
'''
TILE = ROW.replace('Out + r, total / N', 'Out + i, x - total / N, mask=live')


class GraphTriton(unittest.TestCase):
    def reject(self, src, *changes):
        for before, after in changes:
            with self.subTest(before=before, after=after):
                self.assertIn(before, src)
                with self.assertRaises(Unsupported):
                    parse(src.replace(before, after))

    def test_row_and_matrix_writers(self):
        x, y = input_at(0), input_at(1)
        diff = binary('-', x, y)
        value = unary('divN', reduce_sum(binary('*', diff, diff)))
        reads = (Access(0, 'cell', 'live'), Access(1, 'cell', 'live'))
        self.assertEqual(parse(ROW), Graph('triton', ('X', 'Y'), value, reads, Access(2, 'row', 'owner')))
        self.assertEqual(parse(TILE), Graph('triton', ('X', 'Y'), binary('-', x, value), reads,
                                           Access(2, 'cell', 'live')))
        wrong = parse(ROW.replace('x - y', 'x + y'))
        self.assertNotEqual(wrong.output, value)

    def test_aliases_effect_order_and_dependent_broadcast(self):
        graph = parse('''@triton.jit
def renamed(left, right, result, N, BLOCK: tl.constexpr):
    width = N
    r = tl.program_id(axis=0)
    j = tl.arange(0, BLOCK)
    base = width * r
    ok = width > j
    ptr = right + base
    b = tl.load(j + ptr, other=0.0, mask=ok)
    unused = tl.abs(tl.load(right + (j + base), ok, other=0))
    a = tl.load(base + j + left, ok, 0)
    avg = tl.sum(2.0 * a + b, 0) / width
    z = -tl.abs(a - avg)
    t = tl.sum(tl.where(ok, tl.maximum(0., z + 1), 0.), axis=0)
    tl.store(result + j + base, t + b, ok)
''')
        x, y = input_at(0), input_at(1)
        avg = unary('divN', reduce_sum(binary('+', binary('*', literal(2), x), y)))
        z = unary('neg', unary('abs', binary('-', x, avg)))
        t = reduce_sum(unary('mask', unary('relu', binary('+', z, literal(1)))))
        reads = tuple(Access(i, 'cell', 'live') for i in (1, 1, 0))
        self.assertEqual(graph, Graph('triton', ('left', 'right'), binary('+', t, y), reads,
                                      Access(2, 'cell', 'live')))

    def test_inline_loads_and_input_slots(self):
        for count in (1, 8):
            names = tuple(f'Data{i}' for i in range(count))
            source = ROW.split('    x =')[0].replace('X, Y', ', '.join(names))
            source += f'    tl.store(Out + i, tl.load({names[-1]} + i, live, 0) + 2, live)\n'
            self.assertEqual(parse(source), Graph('triton', names, binary('+', input_at(count-1), literal(2)),
                                                  (Access(count-1, 'cell', 'live'),), Access(count, 'cell', 'live')))

    def test_preserve_nonzero_padded_summands(self):
        # The proof engine, not the parser, must check whether the tail vanishes.
        src = ROW.replace('(x - y) * (x - y)', 'tl.maximum(x + 1, 0)')
        summand = unary('relu', binary('+', input_at(0), literal(1)))
        self.assertEqual(parse(src).output, unary('divN', reduce_sum(summand)))
        masked = src.replace('tl.maximum(x + 1, 0)', 'tl.where(live, tl.maximum(x + 1, 0), 0)')
        self.assertEqual(parse(masked).output, unary('divN', reduce_sum(unary('mask', summand))))
        self.assertEqual(evaluate(parse(src), [[0], [0]], block=8), (8,))
        self.assertEqual(evaluate(parse(masked), [[0], [0]], block=8), (1,))

    def test_every_load_is_checked_even_inside_where_or_unused(self):
        for expr in ('tl.load(X + i)', 'tl.where(live, tl.load(Y + i), 0)',
                     'tl.load(X + i, live)', 'tl.load(Out + i, live, 0)',
                     'tl.load(X + r, live, 0)', 'tl.load(Y + i, i < N, 0)',
                     'tl.load(X + i, live, 0, volatile=True)', 'tl.load(X + i, live, x)',
                     'tl.load(X + i, live, 0, mask=live)', 'tl.load(X + i, **options)',
                     'tl.load(X + i, mask=live, mask=live, other=0)'):
            self.reject(ROW, ('total =', f'dead = {expr}\n    total ='))

    def test_bad_offsets_masks_and_owners(self):
        self.reject(ROW, ('r * N', 'r * BLOCK'), ('r * N', 'r * r'), ('r * N', 'r + N'),
                    ('r * N + c', 'c'), ('r * N + c', 'r * N + c + 1'), ('X + i', 'X + Y + i'),
                    ('c < N', 'c <= N'), ('c < N', 'r < N'), ('c < N', 'c < BLOCK'),
                    ('c < N', 'c < N < BLOCK'), ('mask=live', 'mask=True'),
                    ('Out + r', 'Out + i'), ('Out + r', 'Y + r'), ('Out + r', 'Out'),
                    ('total / N)', 'total / N, mask=live)'), ('total / N', 'x'), ('total / N', '1'))
        self.reject(TILE, ('Out + i', 'Out + c'), ('Out + i', 'X + i'), ('x - total', 'total'),
                    (', mask=live)', ')'), (', mask=live)', ', mask=r < N)'),
                    (', mask=live)', ', live, mask=live)'))

    def test_strict_axes_and_constants(self):
        self.reject(ROW, ('program_id(0)', 'program_id(axis=False)'), ('program_id(0)', 'program_id(1)'),
                    ('arange(0, BLOCK)', 'arange(0., BLOCK)'), ('arange(0, BLOCK)', 'arange(0, N)'),
                    ('axis=0', 'axis=1'), ('axis=0', 'axis=0.'), ('axis=0', '0, axis=0'),
                    ('axis=0', 'axis=0, keep_dims=True'), ('axis=0', 'axis=False'),
                    ('x - y', 'x - 1.00000000000000001'), ('x - y', 'x - 32768'),
                    ('x - y', 'x - 1e999'))
        self.reject(ROW, *(('other=0.', 'other=' + bad) for bad in
                           ('1e-999', '1e-8', '1', 'False', '0j', 'evil()', 'None')))

    def test_invalid_numeric_roles(self):
        self.reject(ROW, ('total / N', 'total / BLOCK'), ('total / N', 'total // N'),
                    ('total / N', 'total + r'), ('total / N', 'tl.sum(total, 0)'),
                    ('total / N', 'tl.sum(live, 0)'), ('total / N', 'tl.sum(Y, 0)'),
                    ('x - y', 'tl.maximum(x, 1)'), ('x - y', 'tl.abs(X)'),
                    ('x - y', 'tl.where(live, x, y)'), ('x - y', 'tl.where(c < N, 1, 0)'),
                    ('x - y', 'x.abs()'), ('x - y', 'other.abs(x)'), ('x - y', 'tl.exp(x)'))

    def test_no_shadowing_hidden_calls_or_extra_stores(self):
        self.reject(ROW, ('@triton.jit', '@triton.jit()'), ('tl.constexpr', 'tl.constexpr()'),
                    ('def f', 'def tl'), ('X, Y, Out', 'X, torch, Out'),
                    ('X, Y, Out', 'X, Y, A, B, C, D, E, F, G, Out'),
                    ('r =', 'tl ='), ('total =', 'x = y\n    total ='), ('total =', 'N = 1\n    total ='),
                    ('total =', 'triton = x\n    total ='), ('total =', 'unused = open("file")\n    total ='),
                    ('total =', 'unused = tl.store(Out + i, x, live)\n    total ='),
                    ('total =', 'tl.store(Out + i, x, live)\n    total ='), ('total =', 'dst.attr ='),
                    ('x - y', '(temp := x)'), ('tl.sum', 'getattr(tl, "sum")'),
                    ('total / N)', 'total / N)\n    return x'))

    def test_resource_bounds(self):
        lines = ''.join(f'    z{i+1} = z{i} * z{i}\n' for i in range(9))
        self.reject(ROW, ('    total =', '    z0 = x\n' + lines + '    total ='),
                    ('total / N', '-' * 5000 + 'total'), ('def f', '#' * 12000 + '\ndef f'))
