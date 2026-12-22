"""Integration checks against the GPU fixture sources without importing CUDA."""
import ast
import unittest

from examples.advanced import CASES
from kernelproof import check, generate


class AdvancedCoverage(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(CASES), 7)
        for name, (reference, kernel) in CASES.items():
            with self.subTest(name=name):
                ast.parse(reference)
                ast.parse(kernel)
                self.assertTrue(kernel.startswith('@triton.jit\n'))
                self.assertIn('tl.store(', kernel)
                result = check(reference, kernel)
                self.assertEqual(result.status, 'proved', result.message)
                self.assertTrue(result.verified)
                self.assertIn('#print axioms correct', result.proof)

    def test_advanced_repair(self):
        for name, old, bad, block in [('Online softmax', 'm - new_m', 'new_m - m', 32),
                                      ('FlashAttention', 'm - new_m', 'new_m - m', 32),
                                      ('Distributed attention', 'scale = torch.exp(m - global_m)',
                                       'scale = torch.exp(global_m - m)', 32),
                                      ('LayerNorm', 'x - mean', 'x + mean', 64),
                                      ('Tiled matmul', 'a, b, input_precision', 'b, a, input_precision', 32)]:
            with self.subTest(name=name):
                ref, candidate = CASES[name]
                self.assertIn(old, candidate)
                answers = iter([candidate.replace(old, bad), candidate])
                run = generate(ref, block=block, provider=lambda messages: next(answers))
                self.assertEqual(run.kernel, candidate, run)
                self.assertEqual([step.result.status for step in run.trace], ['unsupported', 'proved'])

    def test_decimal_underflow(self):
        # Never treat a nonzero exact literal as mathematical zero on the
        # strength of CPython rounding its token during AST construction.
        for name in ('RoPE', 'SwiGLU', 'LayerNorm', 'Tiled matmul', 'FlashAttention'):
            ref, kernel = CASES[name]
            self.assertIn('0.)', kernel)
            self.assertEqual(check(ref, kernel.replace('0.)', '1e-999)')).status, 'unsupported')

    def test_distributed_includes_host_and_local_kernel(self):
        reference, kernel = CASES['Distributed attention']
        self.assertIn('dist.all_gather(', reference)
        self.assertIn(CASES['FlashAttention'][1], kernel)
        self.assertIn('dist.ReduceOp.MAX', kernel)
        self.assertIn('dist.ReduceOp.SUM', kernel)
