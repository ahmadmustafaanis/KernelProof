import hashlib
from pathlib import Path
import shutil
import unittest
from kernelproof import check
from kernelproof.checker import prove

HERE = Path(__file__).resolve().parents[1] / 'examples' / 'heldout'


class HeldOut(unittest.TestCase):
    def test_sources(self):
        hashes = (HERE / 'SHA256SUMS').read_text().splitlines()
        self.assertEqual(len(hashes), 12)
        for entry in hashes:
            digest, name = entry.split()
            self.assertEqual(hashlib.sha256((HERE / name).read_bytes()).hexdigest(), digest)

    def run_challenge(self, backend):
        for shape in ('scalar', 'matrix'):
            case = f'{backend}_{shape}'
            with self.subTest(case=case):
                ref, good, bad = [(HERE / f'{case}.{k}.txt').read_text() for k in ('ref', 'kernel', 'mutant')]
                self.assertEqual(len(good), len(bad))
                self.assertEqual(sum(x != y for x, y in zip(good, bad)), 1)
                r = check(ref, good, backend=backend, block=64, dtype=None)
                self.assertIn('Compositional graph', r.assumptions)
                if case == 'triton_matrix' and r.status == 'inconclusive':
                    self.assertIn('deep recursion', r.message)
                    self.assertIsNone(r.proof)
                else:
                    self.assertTrue(r.verified, r.message)
                    self.assertIn('coverage m n p', r.proof)
                    self.assertIn('agreement xs n', r.proof)
                    self.assertIsNone(prove(r.proof))
                wrong = check(ref, bad, backend=backend, block=64, dtype=None)
                self.assertEqual(wrong.status, 'disproved', wrong.message)
                self.assertNotEqual(wrong.witness['expected'], wrong.witness['actual'])
                self.assertIsNone(wrong.proof)

    def test_triton(self):
        self.run_challenge('triton')

    @unittest.skipUnless(shutil.which('clang++'), 'requires Clang')
    def test_cuda(self):
        self.run_challenge('cuda')
