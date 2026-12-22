import unittest

from examples.advanced import CASES
from kernelproof import layer
from kernelproof.checker import prove
from kernelproof.frontend import Unsupported


REF, KERNEL = CASES['LayerNorm']


class LayerProofs(unittest.TestCase):
    def test_actual_source(self):
        parsed = layer.parse_reference(REF)
        source = layer.certificate(parsed, KERNEL, 64)
        self.assertIn('theorem varianceEq', source)
        self.assertIn('1 / 100000', source)
        self.assertNotRegex(source, r'@[A-Z]+@')
        self.assertNotIn('sorry', source)
        self.assertIn('grid=(M,)', layer.contract(parsed, 64))
        self.assertIn('tl.where', layer.prompt(parsed, 64))
        self.assertIsNone(prove(source))

    def test_regrouped_affine_and_named_masks(self):
        ref = '''def norm(t, scale, shift):
    return torch.nn.functional.layer_norm(t, [t.shape[-1]], bias=shift, weight=scale, eps=0.003)
'''
        kernel = '''@triton.jit
def normalize(A, G, Beta, Y, D, BLOCK: tl.constexpr):
    base = D * tl.program_id(axis=0)
    j = tl.arange(0, BLOCK)
    ok = j < D
    gain = tl.load(G+j, mask=ok, other=0)
    val = tl.load(A+base+j, mask=ok, other=0)
    diff = val - tl.sum(val, axis=0) / D
    c = tl.where(ok, diff, 0.)
    inv = tl.rsqrt(tl.sum(c*c, 0) / D + 3e-3)
    y = gain * (inv * c) + tl.load(Beta+j, ok, 0.)
    tl.store(Y+base+j, y, mask=ok)
'''
        source = layer.certificate(layer.parse_reference(ref), kernel, 1024)
        self.assertIn('3 / 1000', source)
        self.assertIn('(paramLoad w n j) * ((1 / root', source)
        self.assertNotRegex(source, r'\bgain\b')
        self.assertIsNone(prove(source))

    def test_wrong_kernel(self):
        parsed = layer.parse_reference(REF)
        for before, after in [
            ('program_id(0)', 'program_id(1)'), ('arange(0', 'arange(1'), (' * D +', ' * BLOCK +'),
            ('X + i', 'X + col'), ('W + col', 'W + i'), ('B + col', 'W + col'),
            ('Out + i', 'Out + col'), ('Out + i', 'X + i'), ('+ b, col < D', '+ b, col <= D'),
            ('X + i, col < D', 'X + i, i < D'), ('B + col, col < D, 0.', 'B + col'),
            ('W + col, col < D, 0.', 'W + col, col < D, 1.'),
            ('tl.sum(x, 0)', 'tl.sum(x, False)'), ('tl.sum(x, 0) / D', 'tl.sum(x, 0) / BLOCK'),
            ('x - mean', 'mean - x'), ('tl.where(col < D, x - mean, 0.)', 'x - mean'),
            ('x - mean, 0.', 'x - mean, 1.'), ('centered * centered', 'x * x'),
            ('centered, 0) / D', 'centered, 0) / (D - 1)'), ('rsqrt', 'sqrt'),
            ('1.e-5', '1.00000000000000001e-5'), ('1.e-5', '1.e-8'), (' * w + b', ' * w + w'),
            ('centered * tl.rsqrt', 'x * tl.rsqrt'), (' * w + b', ' * centered + b'),
            ('    w =', '    mean = x\n    w ='), ('    w =', '    unused = tl.load(X+i)\n    w ='),
            ('    w =', '    tl.store(X+i, x)\n    w ='), ('    w =', '    z = unknown()\n    w ='),
            ('tl.sum(x, 0)', 'tl.sum(x, 0, axis=0)'), ('tl.constexpr', 'evil()'),
            ('@triton.jit', '@triton.jit()'), ('    w =', '    tl = x\n    w =')]:
            with self.subTest(after=after):
                self.assertIn(before, KERNEL)
                with self.assertRaises(Unsupported):
                    layer.certificate(parsed, KERNEL.replace(before, after), 128)

    def test_wrong_reference(self):
        for before, after in [('x.shape', 'weight.shape'), ('[-1]', '[0]'), ('[-1]', '[-True]'),
                              ('weight, bias, eps', 'bias, weight, eps'), ('1e-5', '0'),
                              ('1e-5', 'evil()'), ('1e-5', '1e-5, eps=1e-5'),
                              ('torch.nn', 'custom.nn'), ('return', 'foo(); return')]:
            with self.subTest(after=after):
                self.assertIn(before, REF)
                with self.assertRaises(Unsupported):
                    layer.parse_reference(REF.replace(before, after))
