"""Static lowering and Lean checks; the GPU sources are data only."""
import unittest

from examples.advanced import CASES
from examples.sources import read_functions
from kernelproof import checker, flash
from kernelproof.frontend import Unsupported


LOCAL = CASES['FlashAttention']
SHARDED = CASES['Distributed attention']


class FlashTests(unittest.TestCase):
    def test_attention_certificates(self):
        for reference, kernel in (LOCAL, SHARDED):
            r = flash.parse_reference(reference)
            self.assertEqual(r.distributed, reference == SHARDED[0])
            self.assertIn('PARTIAL=', flash.contract(r, 128))
            self.assertIn('tl.dot', flash.prompt(r, 128))
            proof = flash.certificate(r, kernel, 128)
            self.assertIn('theorem invariant', proof)
            self.assertEqual('theorem merge' in proof, r.distributed)
            self.assertIsNone(checker.prove(proof))

    def test_alternate_dataflow(self):
        reference, kernel = LOCAL
        reference = reference.replace('return torch', 'query = q[None,None]\n    return torch').replace(
            'q[None, None]', 'query')
        kernel = (kernel.split('    if PARTIAL:')[0] + '    ' + kernel.split('    else:\n')[1].lstrip())
        kernel = (kernel.replace('new_m', 'pivot_tmp').replace('tl.trans(k)', 'kt')
                  .replace('scores = tl.dot', 'kt = tl.trans(k)\n        scores = tl.dot')
                  .replace('j[:, None]*D', 'D*j[:, None]').replace('tl.sum(p, 1)', 'tl.sum(p, axis=1)')
                  .replace('z * scale', 'scale * z').replace('K + kv', 'K + j[:, None]*D + d[None, :]')
                  .replace('Q + offset, r[:, None] < M, 0.', 'Q + offset, mask=r[:, None] < M, other=0.'))
        proof = flash.certificate(flash.parse_reference(reference), kernel, 32)
        self.assertNotIn('pivot_tmp', proof)
        self.assertIsNone(checker.prove(proof))

    def _reject(self, case, mutations, ref=False):
        reference, kernel = case
        for old, new in mutations:
            with self.subTest(old=old, new=new):
                source = reference if ref else kernel
                self.assertIn(old, source)
                changed = source.replace(old, new, 1)
                with self.assertRaises(Unsupported):
                    if ref:
                        flash.parse_reference(changed)
                    else:
                        flash.certificate(flash.parse_reference(reference), changed, 128)

    def test_one_extra_key_in_partial_tile(self):
        ref, good = LOCAL
        bad = read_functions('flash_tail_bug.py')['flash_kernel']
        self.assertNotEqual(good, bad)
        self.assertEqual(bad, good.replace('j[None, :] < N', 'j[None, :] <= N', 1))
        self.assertTrue(checker.check(ref, good, block=32).verified)
        result = checker.check(ref, bad, block=32)
        self.assertIn(result.status, ('unsupported', 'disproved'))
        self.assertIsNone(result.proof)

    def test_wrong_local_semantics(self):
        self._reject(LOCAL, [
            ('@triton.jit', '@evil()'), ('tl.program_id(0)', 'tl.program_id(1)'),
            ('r[:, None]*D', 'r[:, None]*BN'), ('0, N, BN', '0, M, BN'), ('K + kv', 'V + kv'),
            ('j[:, None] < N', 'j[:, None] < M'), ('r[:, None] < M', 'r[:, None] <= M'),
            ('j[None, :] < N', 'j[:, None] < N'), ('tl.trans(k)', 'k'),
            ('"ieee"', '"tf32"'), ('-0.5', '-0.50000000000000000001'),
            ('< M, 0.', '< M, 1e-400'), ('-0.5', '-0.25'), ('tl.max(scores, 1)', 'tl.max(scores, 0)'),
            ('scores, float("-inf")', 'scores, 0.'), ('m - new_m', 'new_m - m'),
            ('scores - new_m', 'scores - m'), ('tl.dot(p, v', 'tl.dot(p, k'),
            ('acc * scale[:, None]', 'acc'), ('z * scale', 'z'), ('m = new_m', 'm = m'),
            ('acc / z', 'acc * z'), ('Max + r', 'Sum + r'), ('Out + offset', 'Q + offset'),
            ('if PARTIAL:', 'if True:'), ('if PARTIAL:', 'tl.store(Q+offset,acc)\n    if PARTIAL:'),
            ('m = new_m', 'm = new_m\n        dangerous()'), ('tl.sum(p, 1)', 'tl.sum(p, axis=1, axis=1)'),
            ('q = tl.load', 'tl = q = tl.load'), ('for start', 'stale = z\n    for start'),
            ('m = new_m', 'm = new_m\n        offset = kv'),
            ('    else:', '    else:\n        z = tl.zeros((BM,), tl.float32)'),
            ('for start', 'for r'), ('@triton.jit', 'def broken('),
        ])

    def test_wrong_collectives(self):
        self._reject(SHARDED, [
            ('rows, 32', 'rows, 64'), ('32, 32, True', '32, 32, False'), ('k.shape[0]', 'v.shape[0]'),
            ('q, k, v, acc, m, z', 'q, k, v, acc, z, m'), ('m.clone()', 'm'),
            ('ReduceOp.MAX', 'ReduceOp.SUM'), ('m - global_m', 'global_m - m'),
            ('acc.mul_(scale[:, None])', 'acc.mul_(scale)'), ('all_reduce(z,', 'all_reduce(acc,'),
            ('return acc / z', 'return acc / m'), ('global_m =', 'dist ='),
            ('return acc, m, z', 'return acc, z, m'), ('acc = torch.empty_like(q)', 'acc = q'),
            ('z.mul_(scale)', 'z.mul_(scale)\n    dist.barrier()'),
        ])

    def test_bad_reference(self):
        self._reject(LOCAL, [('k[None, None]', 'q[None, None]'), ('[0, 0]', '[0, 1]'),
                             ('return torch', 'evil()\n    return torch'), ('q, k, v', 'q, q, v'),
                             ('v[None, None]', 'v[None, None], is_causal=True')], ref=True)
        self._reject(SHARDED, [('keys, k', 'keys, v'), ('torch.cat(values)', 'torch.cat(keys)'),
                               ('for _ in', 'for k in'), ('dist.get_world_size()', '2'),
                               ('def attention', 'def other'), ('dist.all_gather(keys, k)', 'pass')], ref=True)
