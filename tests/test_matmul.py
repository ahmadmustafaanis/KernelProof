import unittest

from examples.advanced import CASES
from kernelproof import checker, matmul
from kernelproof.frontend import Unsupported


REF, KERNEL = CASES['Tiled matmul']


class MatmulProofs(unittest.TestCase):
    def test_example(self):
        parsed = matmul.parse_reference(REF)
        source = matmul.certificate(parsed, KERNEL, 32)
        self.assertIsNone(checker.prove(source))
        for theorem in ('flatten', 'unpad', 'safety', 'correct'):
            self.assertIn('theorem ' + theorem, source)
        self.assertIn('BM=32, BN=BK=32', matmul.contract(parsed, 32))
        self.assertIn('range(0,K,BK)', matmul.prompt(parsed, 128))

    def test_equivalent_lowerings(self):
        parsed = matmul.parse_reference('def product(left, right): return left @ right')
        self.assertEqual(parsed, matmul.parse_reference('def f(left,right): return torch.mm(left,right)'))
        kernel = (KERNEL.replace('tl.program_id(0) * BM', 'BM * tl.program_id(axis=0)')
                  .replace('a = tl.load(A + r[:, None]*K + k[None, :], (r[:, None] < M) & (k[None, :] < K), 0.)',
                           'offset = k[None, :] + K*r[:, None]\n'
                           '        valid = (k[None, :] < K) & (r[:, None] < M)\n'
                           '        a = tl.load(A+offset, other=0, mask=valid)')
                  .replace('acc += tl.dot(a, b, input_precision="ieee")',
                           'part = tl.dot(a,b,input_precision="ieee")\n        acc = acc + part')
                  .replace('acc', 'total').replace('Out', 'destination').replace('BK', 'INNER'))
        self.assertIn('other=0', kernel)
        source = matmul.certificate(parsed, kernel, 128)
        self.assertNotIn('destination', source)
        self.assertIsNone(checker.prove(source))

    def test_wrong_reference(self):
        for src in ('def f(x,y): return y @ x', 'def f(x,y): return x*y',
                    'def f(x,y): return torch.mm(x,y,out=x)', 'def f(x,y): mutate(); return x @ y',
                    'def f(torch,y): return torch.matmul(torch,y)', 'def f(x,y): return x @ y.T'):
            with self.subTest(src=src), self.assertRaises(Unsupported):
                matmul.parse_reference(src)

    def test_reject_unsupported_kernels(self):
        parsed = matmul.parse_reference(REF)
        for before, after in [
            ('program_id(0)', 'program_id(1)'), ('program_id(1)', 'program_id(True)'),
            ('arange(0, BN)', 'arange(1, BN)'), ('(BM, BN)', '(BN, BM)'),
            ('range(0, K, BK)', 'range(0, N, BK)'), ('start +', 'start -'),
            ('r[:, None]*K', 'r[:, None]*N'), ('k[:, None]*N', 'k[None, :]*N'),
            ('k[None, :] < K', 'k[None, :] <= K'), ('k[:, None] < K', 'k[:, None] < N'),
            (' & ', ' | '), ('0.)', '1.)'), ('0.)', 'evil())'), ('0.)', '0., other=0.)'),
            ('dot(a, b', 'dot(b, a'), ('ieee', 'tf32'), ('acc +=', 'acc -='),
            ('acc +=', 'acc ='), ('acc +=', 'tl.store(A, 0)\n        acc +='),
            ('acc +=', 'tl = fake\n        acc +='), ('a = tl.load', 'range = K\n        a = tl.load'),
            ('acc +=', 'a = b\n        acc +='), ('Out + r[:, None]*N', 'Out + r[:, None]*K'),
            ('acc, (r', 'acc + 1, (r'), ('acc, (r', 'acc, (c'), ('store(Out', 'store(A'),
            ('tl.store(', 'side_effect()\n    tl.store('), ('@triton.jit', '@other\n@triton.jit'),
            ('M, N, K,', 'M, N, K=evil(),'), ('tl.constexpr', 'evil()'),
        ]:
            with self.subTest(before=before, after=after):
                self.assertIn(before, KERNEL)
                with self.assertRaises(Unsupported):
                    matmul.certificate(parsed, KERNEL.replace(before, after, 1), 32)
        for block in (0, '32', 33, True):
            with self.assertRaises(Unsupported):
                matmul.certificate(parsed, KERNEL, block)
