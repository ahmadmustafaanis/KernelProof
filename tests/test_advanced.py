"""Integration checks against the GPU fixture sources without importing CUDA."""
import ast
import unittest

from examples.advanced import CASES
from kernelproof import check, generate


class AdvancedCoverage(unittest.TestCase):
    def test_matrix(self):
        supported = {"RoPE", "SwiGLU", "LayerNorm", "Tiled matmul", "Online softmax"}
        self.assertEqual(len(CASES), 7)
        for name, (reference, kernel) in CASES.items():
            with self.subTest(name=name):
                # The checker may stop on the reference. Don't let syntax
                # errors or missing kernel decorators masquerade as coverage.
                ast.parse(reference)
                ast.parse(kernel)
                self.assertTrue(kernel.startswith('@triton.jit\n'))
                self.assertIn('tl.store(', kernel)
                result = check(reference, kernel)
                expected = 'proved' if name in supported else 'unsupported'
                self.assertEqual(result.status, expected, result.message)
                self.assertEqual(result.verified, name in supported)
                self.assertEqual(result.proof is not None, name in supported)

    def test_advanced_repair(self):
        for name, old, bad, block in [('Online softmax', 'm - new_m', 'new_m - m', 32),
                                      ('LayerNorm', 'x - mean', 'x + mean', 64),
                                      ('Tiled matmul', 'a, b, input_precision', 'b, a, input_precision', 32)]:
            with self.subTest(name=name):
                ref, candidate = CASES[name]
                self.assertIn(old, candidate)
                answers = iter([candidate.replace(old, bad), candidate])
                run = generate(ref, block=block, provider=lambda messages: next(answers))
                self.assertEqual(run.kernel, candidate, run)
                self.assertEqual([step.result.status for step in run.trace], ['unsupported', 'proved'])

    def test_distributed_includes_host_and_local_kernel(self):
        reference, kernel = CASES['Distributed attention']
        self.assertIn('dist.all_gather(', reference)
        self.assertIn(CASES['FlashAttention'][1], kernel)
        self.assertIn('dist.ReduceOp.MAX', kernel)
        self.assertIn('dist.ReduceOp.SUM', kernel)
