import unittest

from examples.advanced import CASES
from kernelproof import check, generate


class NonlinearTests(unittest.TestCase):
    def test_equivalent_rotations(self):
        ref, k = CASES['RoPE']
        k = k.replace('a*c - b*s', 'c*a + (-s)*b').replace('b*c + a*s', 's*a + c*b')
        lines = k.splitlines()
        lines[-1], lines[-2] = lines[-2], lines[-1]
        result = check(ref, '\n'.join(lines), block=64)
        self.assertTrue(result.verified, result.message)
        self.assertIn('slot p l t', result.proof)
        self.assertIn('stacked (channels x c s)', result.proof)

    def test_equivalent_gate(self):
        ref, k = CASES['SwiGLU']
        k = k.replace('g * tl.sigmoid(g) * u', 'u * (tl.sigmoid(g) * g)')
        r = check(ref, k, block=64)
        self.assertTrue(r.verified, r.message)
        self.assertIn('1 + _exp', r.proof)

    def test_negative_controls(self):
        for op, old, new in [
                ('RoPE', 'a*c - b*s', 'a*c + b*s'), ('RoPE', 'Sin + i', 'Cos + i'),
                ('RoPE', 'X + 2*i + 1', 'X + 2*i'), ('RoPE', 'Out + 2*i + 1', 'Out + 2*i'),
                ('RoPE', 'Out + 2*i,', 'X + 2*i,'), ('RoPE', 'Cos + i', 'Cos + 2*i'),
                ('RoPE', 'i < Pairs', 'i <= Pairs'), ('RoPE', '2*i + 1', '2*i + 2'),
                ('RoPE', 'valid, 0.', 'valid, evil()'), ('RoPE', 'valid)', 'True)'),
                ('SwiGLU', 'tl.sigmoid(g)', 'tl.sigmoid(u)'), ('SwiGLU', 'g * tl.sigmoid(g)', 'tl.sigmoid(g)'),
                ('SwiGLU', 'i < N', 'i <= N'), ('SwiGLU', 'Up + i', 'Up + i + 1'),
                ('SwiGLU', 'i < N, 0.', 'i < N, 0., mask=i < N')]:
            with self.subTest(old=old, new=new):
                ref, k = CASES[op]
                self.assertIn(old, k)
                r = check(ref, k.replace(old, new))
                self.assertFalse(r.verified)
                self.assertIsNone(r.proof)
        ref, k = CASES['RoPE']
        for old, new in [('0::2', '0::3'), ('dim=-1', 'dim=0'), ('reshape_as(x)', 'reshape_as(cos)')]:
            self.assertEqual(check(ref.replace(old, new), k).status, 'unsupported')

    def test_generation(self):
        for op, old, new in [('RoPE', 'a*c - b*s', 'a*c + b*s'),
                             ('SwiGLU', 'g * tl.sigmoid(g)', 'tl.sigmoid(g)')]:
            ref, k = CASES[op]
            seq = iter([k.replace(old, new), k])
            run = generate(ref, provider=lambda messages: next(seq), max_attempts=2)
            self.assertEqual(run.kernel, k)
            self.assertEqual([a.result.status for a in run.trace], ['disproved', 'proved'])
