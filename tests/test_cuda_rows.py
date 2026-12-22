import shutil
import unittest

from examples.cuda import CASES
from kernelproof import check, generate
from kernelproof.checker import prove


@unittest.skipUnless(shutil.which('clang++'), 'requires Clang CUDA frontend')
class CudaRows(unittest.TestCase):
    def test_shared_reductions(self):
        for name in ('row_sum', 'row_mean', 'row_squares', 'rms'):
            with self.subTest(name=name):
                r = check(*CASES[name], backend='cuda')
                self.assertTrue(r.verified, r.message)
                self.assertIn('treeSum', r.proof)
                self.assertIn('stagesSafe 128', r.proof)
                self.assertIn('__syncthreads', r.assumptions)
                if name == 'rms':
                    self.assertIsNone(prove(r.proof))

    def test_variations(self):
        ref, k = CASES['rms']
        k = (k.replace('buf', 'partials').replace('128', '64')
             .replace('int i = blockIdx.x*n + t;', 'const int base = n*blockIdx.x; int i = t+base;')
             .replace('t < n ?', 'n > t ?').replace('blockDim.x/2', 'blockDim.x>>1')
             .replace('s > 0', '0 < s').replace('s >>= 1', 's /= 2')
             .replace('if (t < s) partials[t] += partials[t+s];',
                      'if (s > t) { partials[t] = partials[t] + partials[s+t]; }')
             .replace('if (t < n) out[i] = a * rsqrtf(partials[0] / n + 1e-5f) * w[t];',
                      'float mean = partials[0] / n; float inv = rsqrtf(mean + 0.00001f);\n'
                      '    if (n > t) { float gain = w[t]; out[i] = inv * gain * a; }'))
        self.assertIn('float gain', k)
        self.assertTrue(check(ref, k, backend='cuda', block=64).verified)
        self.assertEqual(check(ref, k, backend='cuda', block=128).status, 'unsupported')
        unmasked = k.replace('n > t ? x[i] : 0.0f', 'x[i]')
        self.assertEqual(check(ref, unmasked, backend='cuda', block=64).status, 'unsupported')
        full = check(ref, unmasked, backend='cuda', block=64, width=64)
        self.assertTrue(full.verified, full.message)
        self.assertIn('if j < 64 then x (addr n p j)', full.proof)

    def test_reject_malformed_tree(self):
        ref, k = CASES['rms']
        for old, bad in [
                ('__shared__', ''), ('buf[128]', 'buf[127]'), ('int t =', 'short t ='),
                ('blockIdx.x*n', 'blockIdx.x*blockDim.x'), ('threadIdx.x', 'threadIdx.y'),
                ('t < n ?', 't <= n ?'), ('x[i]', 'x[t]'), ('0.0f;', '1.0f;'),
                ('buf[t] = a', 'buf[0] = a'), ('__syncthreads();', ''),
                ('__syncthreads();', 'if(t<n) __syncthreads();'),
                ('        __syncthreads();', '        if (t < s) __syncthreads();'),
                ('        __syncthreads();', ''), ('s > 0', 's > 1'), ('s > 0', 's >= 0'),
                ('s >>= 1', 's >>= 2'), ('s >>= 1', 's -= 1'), ('s >>= 1', ''),
                ('s = blockDim.x/2', 's = n/2'), ('t < s', 't <= s'),
                ('buf[t+s]', 'buf[t+s+1]'), ('buf[t+s]', 'buf[t]'),
                ('buf[t] +=', 'buf[s] +='), ('buf[t] +=', 'buf[t] -='),
                ('< s) buf', '< s) return; buf'), ('buf[0] / n', 'buf[1] / n'),
                ('if (t < n)', 'if (t <= n)'), ('out[i]', 'out[t]'), ('w[t]', 'w[i]'),
                ('w[t]', 'out[i]'), ('w[t]', 'x[t]'), ('1e-5f', '-1e-5f'),
                ('if (t < n)', 'float bad = w[t]; if (t < n)'),
                ('buf[t] = a', 'float stale = buf[0]; buf[t] = a'),
                ('buf[t] = a', 'out[i] = 1; buf[t] = a'), ('int i =', 'int t2 = t++; int i =')]:
            with self.subTest(old=old, bad=bad):
                self.assertIn(old, k)
                r = check(ref, k.replace(old, bad, 1), backend='cuda')
                self.assertEqual(r.status, 'unsupported', r)
        ref, k = CASES['row_sum']
        for old, bad in [('t == 0', 't == 1'), ('out[blockIdx.x]', 'out[0]'), ('t == 0', 't < n')]:
            self.assertEqual(check(ref, k.replace(old, bad), backend='cuda').status, 'unsupported')

    def test_exact_counterexamples(self):
        for op, old, bad in [('row_sum', 'buf[t] = a;', 'buf[t] = a*a;'),
                             ('row_mean', '/ n;', '/ blockDim.x;'), ('row_squares', 'a*a', 'a'),
                             ('rms', '* w[t]', ''), ('rms', '1e-5f', '1e-6f'),
                             ('rms', '/ n +', '/ blockDim.x +')]:
            ref, k = CASES[op]
            self.assertIn(old, k)
            r = check(ref, k.replace(old, bad), backend='cuda')
            self.assertEqual(r.status, 'disproved', r)
            self.assertNotEqual(r.witness['actual_squared'], r.witness['expected_squared'])

    def test_repair_and_fail_closed(self):
        for name in ('rms', 'row_mean'):
            ref, k = CASES[name]
            proposals = iter([k.replace('__syncthreads();', '', 1), k.replace('/ n', '/ blockDim.x'), k])
            prompts = []

            def provider(messages):
                prompts.append(messages)
                return next(proposals)

            g = generate(ref, backend='cuda', provider=provider)
            self.assertIn('__shared__', prompts[0][0]['content'])
            self.assertIn('witness', prompts[-1][-1]['content'])
            self.assertEqual(g.kernel, k, g)
            self.assertEqual([s.result.status for s in g.trace], ['unsupported', 'disproved', 'proved'])
