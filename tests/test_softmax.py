import unittest

from examples.advanced import CASES
from kernelproof import checker, softmax
from kernelproof.frontend import Unsupported


REF, KERNEL = CASES['Online softmax']
VARIANT = '''@triton.jit
def stream(P, Q, N, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    base = N * tl.program_id(axis=0)
    mass = tl.full((), 0.0, tl.float32)
    high = tl.full((), float('-inf'), tl.float32)
    for j in range(0, N, BLOCK):
        col = lane + j
        ok = col < N
        v = tl.load(P + (base + col), other=float('-inf'), mask=ok)
        prior = high
        high = tl.maximum(tl.max(v, axis=0), prior)
        rescale = tl.exp(prior - high)
        chunk = tl.sum(tl.exp(v - high), axis=0)
        mass = chunk + rescale * mass
    for k in range(0, N, BLOCK):
        idx = k + lane
        off = idx + base
        val = tl.load(P + off, idx < N, other=float('-inf'))
        result = tl.exp(val - high) / mass
        tl.store(Q + off, result, mask=idx < N)
'''


class OnlineSoftmax(unittest.TestCase):
    def test_proofs(self):
        for src, candidate, block in [(REF, KERNEL, 128),
                                      ('def f(a): return a.softmax(1)', VARIANT, 1024)]:
            with self.subTest(block=block):
                parsed = softmax.parse_reference(src)
                lean = softmax.certificate(parsed, candidate, block)
                self.assertIn('theorem invariant', lean)
                self.assertIn('theorem append_tile', lean)
                self.assertIn('theorem mass_positive', lean)
                self.assertNotIn('sorry', lean)
                self.assertIsNone(checker.prove(lean))
                self.assertIn('grid=(M,)', softmax.contract(parsed, block))
                self.assertIn('tl.maximum', softmax.prompt(parsed, block))

    def test_reference(self):
        softmax.parse_reference('def f(a): return torch.nn.functional.softmax(a, -1)')
        for expr in ('torch.softmax(x, dim=0)', 'x.softmax(True)', 'x.softmax(1.0)',
                     'torch.softmax(x+x, -1)', 'torch.softmax(x, -1, dim=1)',
                     'torch.softmax(x, dim=-1, dtype=evil())', 'other.softmax(-1)',
                     'torch.log_softmax(x, dim=-1)', 'x.softmax(-1, **kwargs)'):
            with self.subTest(expr=expr), self.assertRaises(Unsupported):
                softmax.parse_reference('def f(x): return ' + expr)

    def test_reject_mutations(self):
        parsed = softmax.parse_reference(REF)
        for before, after in [
            ('m - new_m', 'new_m - m'), ('x - new_m', 'x - m'), ('x - m)', 'm - x)'),
            ('z * tl.exp', 'z + tl.exp'), (' / z,', ' * z,'), (' / z,', ' / N,'),
            ('tl.sum', 'tl.max'), ('tl.max(x, 0)', 'tl.max(x, 1)'),
            ('tl.maximum(m,', 'tl.maximum(z,'), ('m = new_m', 'm = m'),
            ('        m = new_m\n', ''), ('        z = z', '        m = new_m\n        z = z'),
            ('(), 0.', '(), 1.'), ('(), 0.', '(), 1e-999'), ('tl.float32', 'tl.float16'),
            ('program_id(0)', 'program_id(False)'), ('* N', '* BLOCK'),
            ('range(0, N, BLOCK)', 'range(1, N, BLOCK)'), ('start +', 'row +'),
            ('arange(0, BLOCK)', 'arange(0, N)'), ('i < N', 'i <= N'),
            ('X + row', 'Out + row'), ('Out + row + i', 'Out + i'),
            ('i < N, float("-inf")', 'i < N, 0.'), (' / z, i < N', ' / z, i < BLOCK'),
            (' / z, i < N', ' / z, i < N, mask=i < N'),
            ('    row =', '    unused = evil()\n    row ='),
            ('        m = new_m', '        m = new_m\n        tl.store(Out, z)'),
            ('        x =', '        unused = tl.load(X)\n        x ='),
            ('    for start', '    float = row\n    for start'),
            ('def softmax_kernel', 'def range'), ('for start in', 'for z in'),
            ('    for start', '    m = z\n    for start'),
            ('    for start', '    alias = m\n    for start'),
            ('        tl.store', '        z = m\n        tl.store'),
        ]:
            with self.subTest(before=before, after=after):
                self.assertIn(before, KERNEL)
                with self.assertRaises(Unsupported):
                    softmax.certificate(parsed, KERNEL.replace(before, after, 1), 128)
        with self.assertRaises(Unsupported):
            softmax.certificate(parsed, KERNEL + '    else:\n        evil()\n', 128)
        for block in (True, 0, 12, '128', 2048):
            with self.assertRaises(Unsupported):
                softmax.certificate(parsed, KERNEL, block)
