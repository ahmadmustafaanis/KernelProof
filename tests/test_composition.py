"""End-to-end compositional verification through the public APIs."""
import json
import shutil
import unittest
from unittest.mock import patch

from examples.composition import REFERENCE, TRITON, CUDA
from kernelproof import check, generate
from kernelproof.checker import prove
from kernelproof.graph_python import parse as spec
from kernelproof.graph_triton import parse as tile
from kernelproof.graph import evaluate


def triton(value, vector=False):
    body = TRITON.split('    cross')[0]
    store = f'Out+i, {value}, mask=j<N' if vector else f'Out+r, {value}'
    return body + f'    tl.store({store})'


class Compositions(unittest.TestCase):
    def test_reduction_decomposition(self):
        for backend, source in [('triton', TRITON), ('cuda', CUDA)]:
            if backend == 'cuda' and not shutil.which('clang++'):
                continue
            with self.subTest(backend=backend):
                r = check(REFERENCE, source, backend=backend)
                self.assertTrue(r.verified, r.message)
                self.assertIn('Compositional graph', r.assumptions)
                self.assertIn('physical2Eq', r.proof)
                self.assertNotIn('distance', r.proof)
                self.assertIsNone(prove(r.proof))
                bad = check(REFERENCE, source.replace('- 2*', '+ 2*'), backend=backend)
                self.assertEqual(bad.status, 'disproved', bad)
                self.assertNotEqual(bad.witness['expected'], bad.witness['actual'])
                self.assertEqual(bad.levels['L3'].status, 'proved')
                self.assertIsNone(bad.proof)

    def test_centered_rewrite_without_named_operation(self):
        ref = '''def arbitrary(a, b):
    z = a - b
    mu = z.mean(1, keepdim=True)
    return ((z-mu)**2).mean(1)'''
        source = triton('(tl.sum((x-y)*(x-y),0) - tl.sum(x-y,0)*tl.sum(x-y,0)/N)/N')
        r = check(ref, source, block=32)
        self.assertTrue(r.verified, r.message)
        for n in (1,2,31,32):
            for p in range(2):
                row = [[j-3*p for j in range(n)], [(j*j+2*p)%7 for j in range(n)]]
                self.assertEqual(evaluate(spec(ref), row, 32), evaluate(tile(source), row, 32))

    def test_tail_after_nonlinearity(self):
        ref = 'def a(x,y): return torch.relu(x-y+1).sum(-1)'
        term = 'tl.maximum(x-y+1, 0)'
        wrong = triton(f'tl.sum({term},0)')
        good = triton(f'tl.sum(tl.where(j<N, {term}, 0.),0)')
        self.assertTrue(check(ref, good).verified)
        bad = check(ref, wrong, width=3, block=32)
        self.assertEqual((bad.witness['expected'],bad.witness['actual']), ('3','32'))
        self.assertTrue(check(ref, wrong, width=32, block=32).verified)

    def test_shapes_and_guards(self):
        ref = 'def f(a,b): return a + (a*b).sum(1,keepdim=True)'
        source = triton('x + tl.sum(y*x,0)', True)
        self.assertTrue(check(ref, source).verified)
        for bad_ref,bad_kernel in [(ref.replace('True','False'),source), (ref,TRITON),
                (ref,source.replace('j < N','j <= N')), (ref,source.replace('r*N', 'r*BLOCK')),
                (ref,source.replace('    x =','    unused = tl.load(A+i)\n    x ='))]:
            r = check(bad_ref,bad_kernel)
            self.assertEqual(r.status,'unsupported', r)
            self.assertIsNone(r.proof)
        self.assertFalse(check(ref, source, items_per_lane=2).verified)

    @unittest.skipUnless(shutil.which('clang++'), 'requires Clang')
    def test_direct_scan_broadcast(self):
        ref = 'def f(a,b): return torch.abs(a) * (a*b).mean(-1,keepdim=True)'
        source = CUDA.replace('out[row] = yy - 2*xy + xx;', '''for(int j=0; j<n; j++) {
        int i=row*n+j; out[i] = fabsf(a[i]) * (xy/n);
    }''')
        r = check(ref, source, backend='cuda')
        self.assertTrue(r.verified, r.message)
        self.assertIn('∃ q t k', r.proof)
        self.assertFalse(check(ref, source.replace('xy += u*v', 'xy += xx*v'),backend='cuda').verified)

    def test_generate_and_no_false_success(self):
        history = []
        proposals = iter([TRITON.replace('x*y','x*x'), TRITON])
        def model(messages):
            history.append(messages)
            return next(proposals)
        r = generate(REFERENCE, provider=model)
        self.assertEqual([s.result.status for s in r.trace], ['disproved','proved'])
        self.assertIn('tl.where', history[0][0]['content'])
        self.assertIsNotNone(json.loads(history[1][-1]['content'])['witness'])
        with patch('kernelproof.checker.prove', return_value='proof unavailable'):
            self.assertEqual(check(REFERENCE,TRITON).status,'inconclusive')
            self.assertIsNone(generate(REFERENCE, provider=lambda _: TRITON).kernel)
