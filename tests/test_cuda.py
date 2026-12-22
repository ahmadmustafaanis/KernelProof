"""Untrusted examples here are only statically parsed, never compiled to code."""
import json
import shutil
import unittest
from unittest.mock import patch

from examples.cuda import REFERENCE, SOURCES
from kernelproof import check, generate
from kernelproof.checker import prove

GOOD = SOURCES['fused']
BAD = SOURCES['fused_wrong']


class Screening(unittest.TestCase):
    def test_reject_before_clang(self):
        with patch('kernelproof.cuda.subprocess.run') as invoke:
            for payload in ['#include <file>', '%:include <file>', '??=include <file>',
                            '__has_include("file")', '_Pragma("message")', '__asm__("foo");',
                            'import some_module;', 'int x = __LINE__;', 'int x=0;\\\n', '[[deprecated]]',
                            '/* */ #define n 0', 'template<int T> class C;', 'x' * 13000, 'a+'*500]:
                with self.subTest(payload=payload[:20]):
                    src = GOOD.replace('    int i', payload + '\n    int i')
                    self.assertEqual(check(REFERENCE, src, backend='cuda').status, 'unsupported')
            invoke.assert_not_called()

    def test_tool_missing(self):
        with patch('kernelproof.cuda.shutil.which', return_value=None):
            self.assertEqual(check(REFERENCE, GOOD, backend='cuda').status, 'inconclusive')
        self.assertEqual(check(REFERENCE, GOOD).status, 'unsupported')
        self.assertIsNone(generate(REFERENCE, backend='unknown', provider=lambda _: self.fail()).kernel)


@unittest.skipUnless(shutil.which('clang++'), 'requires Clang CUDA frontend')
class CudaPointwise(unittest.TestCase):
    def test_replay_and_witness(self):
        result = check(REFERENCE, GOOD, backend='cuda')
        self.assertTrue(result.verified, result.message)
        self.assertIsNone(prove(result.proof))
        self.assertIn('CUDA', result.assumptions)
        self.assertNotIn('fused', result.proof)
        bad = check(REFERENCE, GOOD.replace('a*a -', 'a*a +'), backend='cuda')
        self.assertEqual(bad.status, 'disproved')
        self.assertEqual(bad.witness['actual'], 2)
        self.assertEqual(bad.witness['expected'], 0)

    def test_renaming_index_aliases_and_expression_order(self):
        src = '''__global__ void combo(const float* __restrict__ A, float* B, const float* C,
                                  float* Z, unsigned N) {
            const unsigned lane = threadIdx.x;
            unsigned base = blockDim.x * blockIdx.x;
            unsigned j = lane + base;
            if (N > j) {
                const float t = A[j] - B[j];
                Z[j] = 3.0f * C[j] + t*t;
            }
        }'''
        ref = 'def f(a,b,c): return (a-b)*(a-b)+c*3'
        r = check(ref, src, backend='cuda', block=256)
        self.assertTrue(r.verified, r.message)
        self.assertIn('p * 256', r.proof)
        r = check(ref, src.replace('B[j]', 'A[j]'), backend='cuda')
        self.assertEqual(r.status, 'disproved')
        simple = '''__global__ void neg(float *x, float *y, int N) {
            int id = threadIdx.x + blockIdx.x * blockDim.x;
            if (id < N) y[id] = -x[id];
        }'''
        self.assertTrue(check('def f(x): return -x', simple, backend='cuda').verified)

    def test_fail_closed(self):
        for old, new in [('blockIdx.x', 'blockIdx.y'), ('threadIdx.x', 'blockDim.x'),
                         ('blockDim.x', '128'), ('i >= n', 'i > n'), ('i >= n', 'i != n'),
                         ('return;', 'return; else return;'), ('x[i]', 'x[i+1]'),
                         ('y[i]', 'out[i]'), ('out[i]', 'out[0]'), ('out[i]', 'x[i]'),
                         ('out[i] =', 'out[i] += '), ('out[i] =', 'out[i] = 0; out[i] ='),
                         ('a*a', 'a++ * a'), ('a*a', 'rsqrtf(a)'), ('a*a', 'int(a)*a'),
                         ('float a', 'int a'), ('float a', 'static float a'),
                         ('int i', 'short i'), ('int n', 'int n=3'), ('int n', 'float n'),
                         ('if (i', 'float extra=x[i]; if (i'), ('if (i', '__syncthreads(); if (i'),
                         ('out[i]', 'if (i>0) out[i]'), ('a*a', '(a=1,a*a)'),
                         ('float a = x[i];', 'float a = x[i], z=y[i];')]:
            with self.subTest(new=new):
                self.assertIn(old, GOOD)
                result = check(REFERENCE, GOOD.replace(old, new, 1), backend='cuda')
                self.assertEqual(result.status, 'unsupported', result)
        for src in [GOOD + BAD, GOOD + 'int extra;', GOOD[:-1], GOOD.replace('__global__', '')]:
            self.assertEqual(check(REFERENCE, src, backend='cuda').status, 'unsupported')

    def test_feedback(self):
        seen = []
        answers = iter([BAD, '```cuda\n' + GOOD + '\n```'])

        def model(messages):
            seen.append(messages)
            return next(answers)

        r = generate(REFERENCE, backend='cuda', provider=model, max_attempts=2)
        self.assertEqual(r.kernel, GOOD)
        self.assertEqual([s.result.status for s in r.trace], ['disproved', 'proved'])
        self.assertIn('__global__', seen[0][0]['content'])
        self.assertEqual(json.loads(seen[1][-1]['content'])['witness']['actual'], 2)
