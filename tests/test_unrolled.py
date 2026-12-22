import json
import shutil
import unittest

from examples.unrolled import REFERENCE, TRITON, CUDA
from examples.rows import CASES
from kernelproof import check, generate
from kernelproof.checker import prove


def tile(k, stride):
    lines = ['@triton.jit', 'def map_poly(X, Out, N, BLOCK: tl.constexpr):',
             f'    base = {k} * tl.program_id(0) * BLOCK',
             f'    lane = tl.arange(0, BLOCK) * {stride}']
    for j in reversed(range(k)):
        lines.extend([f'    i{j} = lane + base + BLOCK * {j//stride*stride} + {j%stride}',
                      f'    v{j} = tl.load(X + i{j}, mask=i{j} < N)',
                      f'    tl.store(Out + i{j}, v{j}*v{j}, mask=i{j} < N)'])
    return '\n'.join(lines)


class Unrolled(unittest.TestCase):
    def test_prove_layouts(self):
        for k, s in [(2, 1), (2, 2), (3, 1), (3, 3), (4, 1), (4, 2), (4, 4)]:
            with self.subTest(items=k, stride=s):
                r = check('def square(x): return x*x', tile(k, s), items_per_lane=k, block=32)
                self.assertTrue(r.verified, r.message)
                self.assertEqual(r.items_per_lane, k)
                self.assertIn(f'ceil(N/{32*k})', r.assumptions)
                self.assertIn('theorem layout', r.proof)

    def test_bad_later_output(self):
        bad = TRITON.replace('c*c - d*d', 'c*c + d*d')
        r = check(REFERENCE, bad, items_per_lane=2)
        self.assertEqual(r.status, 'disproved')
        self.assertEqual(r.witness, dict(N=129, index=128, constant_inputs=dict(x=1, y=1),
                                         expected=0, actual=2))
        self.assertIsNone(r.proof)

    def test_attacked_certificate(self):
        r = check(REFERENCE, TRITON, items_per_lane=2)
        self.assertTrue(r.verified, r.message)
        self.assertIsNone(prove(r.proof))
        for before, after in [('l * 1 + 128', 'l * 1 + 127'), (' - ', ' + ')]:
            self.assertIn(before, r.proof)
            self.assertIsNotNone(prove(r.proof.replace(before, after, 1)))

    def test_invalid_effect_graph(self):
        for old, new in [('i + BLOCK', 'i + 1'), ('i + BLOCK', 'i'),
                         ('i + BLOCK', 'i + BLOCK + 1'), ('BLOCK * 2', 'BLOCK'),
                         ('X + j', 'X + i'), ('c*c', 'a*a'), ('mask=j < N', 'mask=i < N'),
                         ('mask=j < N', 'mask=j <= N'), ('Out + j', 'Out + i'),
                         ('    j =', '    dead = i * 32767\n    j ='),
                         ('    j =', '    dead = i * i\n    j ='),
                         ('    j =', '    dead = tl.load(X + i, mask=tl.arange(0, BLOCK) < N)\n    j =')]:
            with self.subTest(new=new):
                self.assertIn(old, TRITON)
                r = check(REFERENCE, TRITON.replace(old, new), items_per_lane=2)
                self.assertEqual(r.status, 'unsupported', r)
        for count in (0, 1, 3, 5, True, 2.0):
            self.assertFalse(check(REFERENCE, TRITON, items_per_lane=count).verified)
        self.assertEqual(check(*CASES['rms'], items_per_lane=2).status, 'unsupported')

    @unittest.skipUnless(shutil.which('clang++'), 'needs Clang')
    def test_cuda_sequence(self):
        def verify(src):
            return check(REFERENCE, src, backend='cuda', items_per_lane=2, block=1024)
        self.assertTrue(verify(CUDA).verified)
        for old, new in [('j < n', 'i < n'), ('x[j]', 'x[i]'), ('out[j]', 'out[i]'),
                         ('i + 1', 'i + 2'), ('int j', 'float bad = x[i]; int j')]:
            self.assertEqual(verify(CUDA.replace(old, new)).status, 'unsupported')
        result = verify(CUDA.replace('(a-b)', '(a+b)'))
        self.assertEqual(result.witness['index'], 1)
        self.assertEqual(result.witness['N'], 2)

    def test_repair(self):
        log = []
        answers = iter([TRITON.replace('c*c -', 'c*c +'), TRITON])

        def provider(messages):
            log.append(messages)
            return next(answers)

        run = generate(REFERENCE, provider=provider, items_per_lane=2)
        self.assertEqual([a.result.status for a in run.trace], ['disproved', 'proved'])
        self.assertEqual(json.loads(log[0][1]['content'])['items_per_lane'], 2)
        self.assertEqual(json.loads(log[1][-1]['content'])['witness']['index'], 128)
        self.assertEqual(run.kernel, TRITON)
