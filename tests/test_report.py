import unittest
from unittest.mock import patch

from examples.demo import KERNEL, REFERENCE, WRONG
from kernelproof import check
from kernelproof.checker import prove


class Hierarchy(unittest.TestCase):
    def test_positive(self):
        r = check(REFERENCE, KERNEL)
        self.assertTrue(r.verified)
        self.assertEqual(list(r.levels), [f'L{i}' for i in range(1, 9)])
        self.assertEqual(r.levels['L1'].status, 'checked')
        for key in ('L2', 'L3', 'L4'):
            self.assertEqual(r.levels[key].evidence, 'lean')
        self.assertIn('L4 Mathematical equivalence: proved', r.summary())
        self.assertEqual(r.levels['L8'].status, 'not_checked')

    def test_wrong_arithmetic_has_independent_layout_proof(self):
        r = check(REFERENCE, WRONG)
        self.assertFalse(r.verified)
        self.assertIsNone(r.proof)
        self.assertIsNone(prove(r.layout_proof, ('safety', 'coverage')))
        self.assertNotIn('theorem correct', r.layout_proof)
        self.assertEqual(r.levels['L3'].status, 'proved')
        self.assertEqual(r.levels['L4'].status, 'disproved')
        self.assertEqual(r.levels['L4'].evidence, 'exact_witness')

    def test_unsupported_does_not_imply_unsafe(self):
        r = check(REFERENCE, KERNEL.replace('offsets < N', 'offsets <= N'))
        self.assertEqual(r.levels['L1'].status, 'unsupported')
        self.assertEqual(r.levels['L4'].status, 'unsupported')
        self.assertEqual(r.levels['L2'].status, 'not_checked')
        self.assertEqual(r.levels['L3'].status, 'not_checked')

    def test_unavailable_lean(self):
        with patch('kernelproof.checker.prove', side_effect=FileNotFoundError):
            r = check(REFERENCE, KERNEL)
            self.assertEqual(r.levels['L2'].status, 'unknown')
            self.assertEqual(r.levels['L4'].status, 'inconclusive')
            bad = check(REFERENCE, WRONG)
            self.assertEqual(bad.status, 'disproved')
            self.assertIsNone(bad.layout_proof)
            self.assertNotEqual(bad.levels['L2'].status, 'proved')
