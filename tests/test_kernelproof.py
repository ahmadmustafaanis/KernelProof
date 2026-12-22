import json
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from examples.demo import KERNEL, REFERENCE, WRONG
from kernelproof import ChatCompletions, check, generate


class Verification(unittest.TestCase):
    def test_ring_and_unique_coverage(self):
        for block in (32, 128, 1024):
            r = check(REFERENCE, KERNEL, block=block)
            self.assertTrue(r.verified, r.message)
            self.assertIn(f'p * {block} + l', r.proof)
            self.assertIn('theorem correct', r.proof)
            self.assertNotIn('sorry', r.proof)
            self.assertNotIn('difference_kernel', r.proof)
            self.assertIn('1 <= N', r.assumptions)
            with self.assertRaises(TypeError):
                bool(r)

    def test_identity_and_affine(self):
        for ref, value in [('x', 'a'), ('torch.add(x, x) - 3 * y', '2*a + (-3)*b')]:
            r = check('def ref(x,y): return ' + ref, KERNEL.replace('a * a - b * b', value))
            self.assertTrue(r.verified, r.message)

    def test_witness(self):
        r = check(REFERENCE, WRONG)
        self.assertEqual(r.status, 'disproved')
        self.assertEqual(r.witness, dict(N=1, index=0, inputs={'x': [1], 'y': [1]},
                                         expected=0, actual=2))
        self.assertIsNone(r.proof)
        self.assertEqual(check(REFERENCE, KERNEL.replace('Y + offsets', 'X + offsets')).status,
                         'disproved')

    def test_reject_noncanonical_or_unsafe(self):
        for before, after in [
            ('axis=0', 'axis=1'), ('axis=0', 'axis=False'),
            ('pid * BLOCK', 'pid + BLOCK'), ('0, BLOCK)', '0, BLOCK * 2)'),
            ('offsets < N', 'offsets <= N'), ('offsets < N', 'N < offsets'),
            ('X + offsets', 'X + offsets + 1'), ('X + offsets', 'Out + offsets'),
            ('mask=mask, other=0', 'other=0'), ('other=0', 'other=evil()'),
            ('mask=mask)', 'mask=True)'), ('mask=mask)', 'mask=mask, mask=mask)'),
            ('Out + offsets', 'Out + pid'), ('Out + offsets', 'X + offsets'),
            ('    b =', '    tl.store(Out + offsets, a, mask=mask)\n    b ='),
            ('    b =', '    mask = False\n    b ='),
            ('    b =', '    tl = a\n    b ='), ('def difference_kernel', 'def tl'),
            ('@triton.jit', '@triton.jit()'), ('N, BLOCK:', 'N, *args, BLOCK:'),
            ('tl.constexpr', 'tl.constexpr = evil()'), ('triton.jit', 'triton.jit\n@evil'),
            ('b * b', 'b ** 2'), ('b * b', 'b * 1.0'), ('b * b', 'b / b'),
        ]:
            with self.subTest(after=after):
                self.assertIn(before, KERNEL)
                self.assertEqual(check(REFERENCE, KERNEL.replace(before, after)).status, 'unsupported')
        for block in (True, 0, 33, 128.0, 2048):
            self.assertEqual(check(REFERENCE, KERNEL, block=block).status, 'unsupported')

    def test_bad_reference(self):
        for src in ['def f(x,y): return torch.sin(x)', 'def f(x): return x',
                    'def f(x,y): return 0', 'def f(x,y): return x.add_(y)',
                    'def f(torch,y): return torch.mul(torch,y)', 'def f(x,y): return x[0]',
                    'def f(x,y): return torch.add(x,y,alpha=2)', 'nope(', ' ' * 12001,
                    'def f(x,y):\n    x += y\n    return x', 'def f(x,y): return True']:
            self.assertEqual(check(src, KERNEL).status, 'unsupported')

    def test_no_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sentinel'
            attack = f"open({str(path)!r}, 'w').close()"
            for bad in [attack + '\n' + KERNEL, KERNEL.replace('    pid', f'    {attack}\n    pid'),
                        KERNEL.replace('tl.constexpr', attack)]:
                g = generate(REFERENCE, provider=lambda _: bad, max_attempts=1)
                self.assertEqual(g.trace[0].result.status, 'unsupported')
                self.assertFalse(path.exists())

    def test_no_proof_no_success(self):
        for response in ('', "'safety' depends on axioms: [sorryAx]\n'correct' depends on axioms: [propext]"):
            with patch('kernelproof.checker.subprocess.run', return_value=subprocess.CompletedProcess(
                    [], 0, stdout=response)):
                self.assertEqual(check(REFERENCE, KERNEL).status, 'inconclusive')
        with patch('kernelproof.checker.subprocess.run', side_effect=FileNotFoundError()):
            g = generate(REFERENCE, provider=lambda _: KERNEL)
            self.assertEqual(g.reason, 'inconclusive')
            self.assertIsNone(g.kernel)

    def test_probes_are_not_proof(self):
        # Zero at every sampled integer but not the zero polynomial.
        product = '*'.join(f'(a-({i}))' for i in range(-9, 10))
        r = check('def ref(x,y): return x', KERNEL.replace('a * a - b * b', f'a + {product}'))
        self.assertEqual(r.status, 'inconclusive', r)
        self.assertIn('Lean failed', r.message)


class GenerationTests(unittest.TestCase):
    def test_feedback_and_repair(self):
        history = []
        replies = iter([WRONG, '```python\n' + KERNEL + '```'])

        def model(messages):
            history.append(messages)
            return next(replies)

        g = generate(REFERENCE, provider=model, block=256)
        self.assertEqual([a.result.status for a in g.trace], ['disproved', 'proved'])
        self.assertEqual(g.trace[-1].result.block, 256)
        self.assertEqual(history[1][-2]['content'], WRONG)
        self.assertEqual(json.loads(history[1][-1]['content'])['witness']['expected'], 0)
        self.assertEqual(g.kernel.strip(), KERNEL.strip())

    def test_termination(self):
        g = generate(REFERENCE, provider=lambda _: 'not code!', max_attempts=2)
        self.assertEqual(len(g.trace), 2)
        self.assertEqual(g.reason, 'attempt limit')
        self.assertIsNone(g.kernel)
        with self.assertRaises(ValueError):
            generate(REFERENCE, provider=lambda _: KERNEL, max_attempts=11)
        self.assertFalse(generate('bad', provider=lambda _: self.fail()).trace)
        g = generate(REFERENCE, provider=lambda _: 1 / 0)
        self.assertEqual(g.reason, 'provider error: ZeroDivisionError')

    def test_loopback_http_provider(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200)
                self.end_headers()
                content = WRONG if len(calls) == 1 else KERNEL
                self.wfile.write(json.dumps({'choices': [{'message': {'content': content}}]}).encode())

            def log_message(self, *args):
                pass

        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                endpoint = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
                g = generate(REFERENCE, provider=ChatCompletions('test', endpoint))
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(g.kernel, KERNEL)
        self.assertEqual(calls[0]['model'], 'test')
        self.assertIn('witness', calls[1]['messages'][-1]['content'])
