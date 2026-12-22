"""Cross-frontend semantic tests: the contract lives in the executor, not syntax."""
import unittest
import shutil

from examples.demo import KERNEL, REFERENCE
from examples.cuda import SOURCES
from kernelproof import check, cuda, ir
from kernelproof.frontend import Parser, Unsupported


class EffectTests(unittest.TestCase):
    def test_arithmetic_uses_numbered_loads(self):
        p = Parser(KERNEL, True).lower()
        self.assertEqual(len(p.effects), 3)
        self.assertEqual(p.effects[-1].value.left.left, ir.Value('load', 0))
        summary = ir.execute(p, 128)
        self.assertEqual(summary.outputs[0].value.left.left, ir.Value('input', 0))
        self.assertEqual([r.buffer for r in summary.reads], [0, 1])
        self.assertEqual(summary.outputs[0].address, ir.FLAT)

    @unittest.skipUnless(shutil.which('clang++'), 'requires Clang CUDA frontend')
    def test_same_summary(self):
        triton = ir.execute(Parser(KERNEL, True).lower(), 128)
        clang = ir.execute(cuda.Pointwise(SOURCES['fused'], 2).lower(), 128)
        self.assertEqual(triton, clang)

    def test_reject_unused_and_wrong_effects(self):
        for read in ['tl.load(X + offsets, mask=offsets <= N)',
                     'tl.load(X + pid, mask=mask)', 'tl.load(Out + offsets, mask=mask)']:
            altered = KERNEL.replace('    tl.store', f'    unused = {read}\n    tl.store')
            self.assertEqual(check(REFERENCE, altered).status, 'unsupported')
        for buffer, address, guard in [(0, ir.FLAT, None), (1, ir.FLAT, ir.Guard(ir.FLAT)),
                                        (0, ir.LANE, ir.Guard(ir.FLAT))]:
            p = ir.Program(1)
            p.load(buffer, address, guard)
            p.store(1, ir.FLAT, ir.Guard(ir.FLAT), ir.Value('int', 1, tensor=False))
            with self.assertRaises(Unsupported):
                ir.execute(p, 128)

    def test_reject_forward_read_reference(self):
        p = ir.Program(1)
        p.store(1, ir.FLAT, ir.Guard(ir.FLAT), ir.Value('load', 1))
        p.load(0, ir.FLAT, ir.Guard(ir.FLAT))
        with self.assertRaises(Unsupported):
            ir.execute(p, 64)
