"""CPU-only coverage checks, not numerical or formal equivalence claims."""
import ast
import unittest

from examples.advanced import CASES
from kernelproof import check


class AdvancedCoverage(unittest.TestCase):
    def test_unsupported(self):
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
                self.assertEqual(result.status, 'unsupported', result.message)
                self.assertFalse(result.verified)
                self.assertIsNone(result.proof)

    def test_distributed_includes_host_and_local_kernel(self):
        reference, kernel = CASES['Distributed attention']
        self.assertIn('dist.all_gather(', reference)
        self.assertIn(CASES['FlashAttention'][1], kernel)
        self.assertIn('dist.ReduceOp.MAX', kernel)
        self.assertIn('dist.ReduceOp.SUM', kernel)
