from dataclasses import replace
from fractions import Fraction
import unittest

from kernelproof import checker, cuda_tree
from kernelproof.frontend import Unsupported
from kernelproof.rows import Reduction, Row


class CudaTreeProofs(unittest.TestCase):
    def test_lean_tree_certificates(self):
        total = Row(Reduction(False, None))
        squares = Row(Reduction(True, None))
        mean = Row(Reduction(False, 'N'))
        rms = Row(Reduction(True, 'N', keepdim=True), Fraction(1, 100000), divide=True)
        weighted = replace(rms, weighted=True)
        for block, width, ref, kernel in [
            (32, None, total, total),
            (64, None, squares, squares),
            (128, 37, mean, Row(Reduction(False, 37))),
            (256, None, mean, mean),
            (512, 512, rms, replace(rms, masked=False)),
            (1024, None, weighted, replace(weighted, divide=False)),
        ]:
            with self.subTest(block=block):
                proof = cuda_tree.certificate(ref, kernel, block, width)
                self.assertIn('runTree (stage a s) (s/2)', proof)
                self.assertIn(f'stagesSafe {block} ({block}/2)', proof)
                self.assertNotIn('f k + tileSum', proof)
                self.assertIn('u = q ∧ v = k' if ref.rms else 'u = q ∧ v = t', proof)
                self.assertIsNone(checker.prove(proof))

    def test_lean_rejects_wrong_partner(self):
        total = Row(Reduction(False, None))
        proof = cuda_tree.certificate(total, total, 32, None)
        broken = proof.replace('a t + a (t+s)', 'a t + a t')
        self.assertNotEqual(proof, broken)
        self.assertIn('Lean failed:', checker.prove(broken))

    def test_structural_gates(self):
        mean = Row(Reduction(False, 'N'))
        rms = Row(Reduction(True, 'N'), Fraction(1, 100000))
        for ref, bad in [(mean, Row(Reduction(True, 'N'))),
                         (mean, Row(Reduction(False, 'BLOCK'))),
                         (mean, replace(mean, masked=False)),
                         (rms, replace(rms, weighted=True)),
                         (rms, replace(rms, epsilon=Fraction(1, 1000)))]:
            with self.subTest(bad=bad), self.assertRaises(Unsupported):
                cuda_tree.certificate(ref, bad, 128, None)
        for block, width in [(96, None), (32, 33), (32, 0)]:
            with self.subTest(block=block, width=width), self.assertRaises(Unsupported):
                cuda_tree.certificate(mean, mean, block, width)
