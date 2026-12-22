import json
from pathlib import Path
import tempfile
import unittest

from examples.rows import CASES
from kernelproof import check, generate


class RowProofs(unittest.TestCase):
    def test_gpu_sources(self):
        for op, pair in CASES.items():
            with self.subTest(op=op):
                r = check(*pair, width=128 if op == 'full' else None)
                self.assertTrue(r.verified, r.message)
                if op != 'fused':
                    self.assertIn('theorem padding', r.proof)
                    self.assertIn('theorem reduced', r.proof)
                    self.assertIn('grid=(M,)', r.assumptions)
                if op in ('rms', 'full'):
                    self.assertIn('theorem unique', r.proof)
                    self.assertIn('1 / 100000', r.proof)
                    self.assertIn('w j', r.proof)
                    self.assertNotIn('axiom ', '\n'.join(line for line in r.proof.splitlines()
                                                         if not line.startswith('--')))

    def test_mean_square_and_unweighted(self):
        ref, k = CASES['squares']
        r = check('def f(x): return torch.square(x).mean(-1)', k.replace('row, total)', 'row, total / N)'), block=32)
        self.assertTrue(r.verified, r.message)
        ref, k = CASES['rms']
        ref = ref.replace('x, w', 'x').replace('/ torch.sqrt', '* torch.rsqrt').replace(' * w\n', '\n')
        k = k.replace('X, W, Out', 'X, Out').replace(' * w,', ',')
        k = '\n'.join(line for line in k.splitlines() if 'W + col' not in line)
        r = check(ref, k, block=1024)
        self.assertTrue(r.verified, r.message)

    def test_disproofs(self):
        for op, before, after in [
            ('row_mean', '/ N', '/ BLOCK'), ('row_mean', '/ N', '/ 3'),
            ('row_sum', 'sum(x,', 'sum(x * x,'), ('squares', 'x * x', 'x'),
            ('rms', '/ N', '/ BLOCK'), ('rms', '/ N', ''), ('rms', '1e-5', '1e-6'),
            ('rms', 'x * inv * w', 'x * inv'), ('rms', 'x * x', 'x')]:
            with self.subTest(op=op, before=before, after=after):
                ref, k = CASES[op]
                self.assertIn(before, k)
                r = check(ref, k.replace(before, after))
                self.assertEqual(r.status, 'disproved', r.message)
                self.assertNotEqual(r.witness['actual_squared'], r.witness['expected_squared'])
                self.assertIsNone(r.proof)

    def test_wrong_axis_or_unsafe(self):
        ref, k = CASES['rms']
        for before, after in [('axis=0', 'axis=1'), ('axis=0', 'axis=False'),
                              ('other=0', 'other=1'), ('other=0', 'other=evil()'),
                              ('mask=mask, other=0', 'mask=mask'), ('mask=mask', 'mask=True'),
                              ('mask=mask', 'mask=col <= N'), ('mask=mask', 'mask=offset < N'),
                              ('W + col', 'W + offset'), ('W + col', 'W + row'),
                              ('row * N', 'row * BLOCK'), ('row * N', 'row + N'),
                              ('X + offset', 'X + col'), ('X + offset', 'Out + offset'),
                              ('Out + offset', 'Out + row'), ('Out + offset', 'X + offset'),
                              ('tl.program_id(0)', 'tl.program_id(1)'), ('tl.rsqrt', 'tl.sqrt'),
                              ('1e-5', '-1e-5'), ('1e-5', '0.0'), ('1e-5', '1.00000000000000001e-5'),
                              ('    inv =', '    col = row\n    inv ='),
                              ('    inv =', '    unused = tl.load(X + offset)\n    inv ='),
                              ('    inv =', '    tl.store(W + col, x, mask=mask)\n    inv =')]:
            with self.subTest(after=after):
                self.assertIn(before, k)
                r = check(ref, k.replace(before, after))
                self.assertEqual(r.status, 'unsupported', r.message)
        for before, after in [('dim=-1', 'dim=0'), ('keepdim=True', 'keepdim=False'),
                              ('x * x', 'x'), ('dim=-1', 'dim=-1, out=x')]:
            self.assertEqual(check(ref.replace(before, after), k).status, 'unsupported')
        ref, k = CASES['row_sum']
        self.assertEqual(check(ref, k.replace('Out + row', 'Out + col')).status, 'unsupported')

    def test_width_contract(self):
        pair = CASES['full']
        for w in (None, True, 0, 127, 129, 128.0):
            self.assertEqual(check(*pair, width=w).status, 'unsupported')
        r = check(*pair, width=32, block=32)
        self.assertTrue(r.verified, r.message)
        self.assertIn('N=32', r.assumptions)
        self.assertIn('n = 32', r.proof)
        ref, k = CASES['row_mean']
        r = check(ref, k.replace('/ N', '/ 37'), width=37)
        self.assertTrue(r.verified, r.message)
        self.assertEqual(check(ref, k.replace('/ N', '/ 37'), width=38).status, 'disproved')
        self.assertEqual(check(*CASES['fused'], width=37).status, 'unsupported')

    def test_generator_repairs(self):
        for op in ('row_mean', 'rms'):
            ref, k = CASES[op]
            log = []

            def model(messages):
                log.append(messages)
                return k.replace('/ N', '/ BLOCK') if len(log) == 1 else k

            run = generate(ref, provider=model, max_attempts=2)
            self.assertEqual(run.kernel, k, run)
            self.assertIn('tl.sum', log[0][0]['content'])
            self.assertEqual(json.loads(log[1][-1]['content'])['witness']['N'], 3)
            self.assertEqual([a.result.status for a in run.trace], ['disproved', 'proved'])

    def test_no_execution(self):
        with tempfile.TemporaryDirectory() as d:
            sentinel = Path(d) / 'bad'
            ref, k = CASES['rms']
            run = generate(ref, provider=lambda _: k.replace('1e-5', f"open('{sentinel}','w')"), max_attempts=1)
            self.assertFalse(sentinel.exists())
            self.assertIsNone(run.kernel)
            self.assertEqual(run.trace[0].result.status, 'unsupported')
