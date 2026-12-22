import shutil
import unittest
from fractions import Fraction

from examples.serial import RMS
from examples.cuda import CASES
from kernelproof import check, generate, ir
from kernelproof.checker import prove
from kernelproof.cuda_rows import RowKernel


class ScratchEffects(unittest.TestCase):
    def test_barriers_are_effects(self):
        fill = ir.Fill('t', ir.Value('input', 0))
        fold = ir.Fold('first', 0, 'n', 1, Fraction(0), 'j', 0)
        effects = [fill, ir.Barrier(), fold, ir.Barrier(), ir.Consume(0)]
        self.assertEqual(ir.execute_scratch(effects, 128), (ir.Reduction(False, None), ir.Schedule.SERIAL_N))
        for sequence in (effects[:1] + effects[2:], effects[:3] + effects[4:], effects[:2] + effects[4:],
                         effects[:-1] + [ir.Consume(1)], effects + [fill]):
            with self.assertRaises(ir.Unsupported):
                ir.execute_scratch(sequence, 128)


@unittest.skipUnless(shutil.which('clang++'), 'requires Clang CUDA frontend')
class SingleOwner(unittest.TestCase):
    def test_schedules_and_prefixes(self):
        ref, tree = CASES['rms']
        whole = RMS.replace('j < n', 'j < blockDim.x').replace('++j', 'j++')
        for source, order in [(tree, ir.Schedule.TREE), (RMS, ir.Schedule.SERIAL_N),
                              (whole, ir.Schedule.SERIAL_BLOCK)]:
            row = RowKernel(source, 2, 128, None).lower()
            self.assertEqual(row.schedule, order)
            self.assertEqual(row.reduction, ir.Reduction(True, 'N'))
            r = check(ref, source, backend='cuda')
            self.assertTrue(r.verified, r.message)
            if source != tree:
                self.assertIn('serialPrefix', r.proof)
                self.assertNotIn('treeSum', r.proof)
                self.assertIn('foldSafe 128 ' + ('n' if source == RMS else '128'), r.proof)
        for n in (1, 37, 128):
            r = check(ref, RMS, backend='cuda', width=n)
            self.assertTrue(r.verified, r.message)

    def test_replay_mutation(self):
        r = check(CASES['rms'][0], RMS, backend='cuda')
        self.assertTrue(r.verified, r.message)
        self.assertIsNone(prove(r.proof))
        bad = r.proof.replace('acc + f i', 'acc + f (i+1)')
        self.assertNotEqual(bad, r.proof)
        self.assertIsNotNone(prove(bad))

    def test_mean(self):
        source = RMS.replace('const float *w, ', '').replace('a * a', 'a')
        source = source[:source.index('    if (t < n) out')] + '    if (t == 0) out[blockIdx.x] = scratch[0] / n;\n}'
        source = source.replace('sum +=', 'sum = sum +').replace('++j', 'j += 1')
        ref = CASES['row_mean'][0]
        r = check(ref, source, backend='cuda')
        self.assertTrue(r.verified, r.message)
        self.assertIn('rowCorrect', r.proof)
        self.assertEqual(check(ref, source.replace('/ n;', '/ blockDim.x;'), backend='cuda').status, 'disproved')

    def test_invalid_effects(self):
        for before, after in [
            ('__syncthreads();\n    if (t ==', 'if (t =='), ('__syncthreads();\n    if (t <', 'if (t <'),
            ('__syncthreads();', 'if(t < n) __syncthreads();'), ('t == 0', 't < n'), ('t == 0', 't == 1'),
            ('j < n', 'j <= n'), ('j < n', 'j < 127'), ('++j', 'j += 2'), ('++j', '--j'),
            ('int j = 0', 'int j = 1'), ('float sum = 0', 'float sum = 1'), ('sum +=', 'sum -='),
            ('scratch[j]', 'scratch[t]'), ('scratch[j]', 'x[j]'), ('scratch[j]', 'scratch[j+1]'),
            ('scratch[0] = sum', 'scratch[1] = sum'), ('scratch[0] = sum', 'scratch[0] = a'),
            ('sum += scratch[j];', 'sum += scratch[j]; __syncthreads();'),
            ('int i =', 'float stale = scratch[0]; int i =')]:
            with self.subTest(before=before, after=after):
                self.assertIn(before, RMS)
                result = check(CASES['rms'][0], RMS.replace(before, after, 1), backend='cuda')
                self.assertEqual(result.status, 'unsupported', result)

    def test_generate_serial_repair(self):
        answers = iter([RMS.replace('++j', 'j += 2'), RMS.replace('1e-5f', '1e-6f'), RMS])
        run = generate(CASES['rms'][0], backend='cuda', provider=lambda _: next(answers))
        self.assertEqual(run.kernel, RMS, run)
        self.assertEqual([s.result.status for s in run.trace], ['unsupported', 'disproved', 'proved'])
