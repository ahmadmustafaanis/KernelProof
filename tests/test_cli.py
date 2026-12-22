"""Black-box checks of the offline agent contract."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from examples.demo import REFERENCE, KERNEL, WRONG
from examples.unrolled import REFERENCE as UNROLL_REF, TRITON
from examples.serial import RMS
from examples.cuda import CASES
from kernelproof.checker import prove


class AgentCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.ref, self.kernel, self.proof = d/'ref.py', d/'candidate.py', d/'proof.lean'
        self.ref.write_text(REFERENCE)
        self.kernel.write_text(KERNEL)

    def invoke(self, status, code, *args, env=None):
        p = subprocess.run([sys.executable, '-m', 'kernelproof', 'check', self.ref, self.kernel, *args],
                           capture_output=True, text=True, env=env, timeout=35)
        self.assertEqual(p.returncode, code, p.stderr or p.stdout)
        self.assertEqual(len(p.stdout.splitlines()), 1)
        reply = json.loads(p.stdout)
        self.assertEqual(reply['status'], status)
        self.assertEqual(reply['verified'], code == 0)
        self.assertNotIn('proof', reply)
        if code:
            self.assertIsNone(reply['proof_path'])
        return reply

    def test_proof_and_overwrite(self):
        r = self.invoke('proved', 0, '--proof', self.proof)
        self.assertEqual(Path(r['proof_path']), self.proof)
        self.assertEqual(r['items_per_lane'], 1)
        self.assertEqual(r['levels']['L4']['status'], 'proved')
        self.assertEqual(r['levels']['L8']['status'], 'not_checked')
        self.assertIn('1 <= N', r['assumptions'])
        self.assertIsNone(prove(self.proof.read_text()))
        self.proof.write_text('keep me')
        self.invoke('error', 4, '--proof', self.proof)
        self.assertEqual(self.proof.read_text(), 'keep me')

    def test_observations(self):
        data = self.ref.parent / 'runs.json'
        data.write_text('[{"expected":[2.0],"actual":[2.0],"repeats":[[3.0]]}]')
        r = self.invoke('proved', 0, '--observations', data, '--dtype', 'float16')
        self.assertEqual(r['levels']['L8']['status'], 'tested_fail')
        self.assertEqual(r['levels']['L6']['metrics']['dtype'], 'float16')
        self.assertEqual(r['levels']['L6']['evidence'], 'caller_outputs')
        self.invoke('error', 4, '--observations', data, '--dtype', 'off')
        self.invoke('error', 4, '--rtol', 'nan')
        data.write_text('[{}]')
        self.invoke('error', 4, '--observations', data)

    def test_disproved(self):
        self.kernel.write_text(WRONG)
        r = self.invoke('disproved', 1, '--proof', self.proof)
        self.assertEqual(r['witness']['actual'], 2)
        self.assertFalse(self.proof.exists())

    def test_unsupported_without_execution(self):
        self.kernel.write_text(f"open({str(self.proof)!r}, 'w')\n" + KERNEL)
        self.invoke('unsupported', 2, '--proof', self.proof)
        self.assertFalse(self.proof.exists())

    def test_missing_tool(self):
        self.invoke('inconclusive', 3, '--proof', self.proof, env=dict(os.environ, PATH=''))
        self.assertFalse(self.proof.exists())

    def test_usage_and_input_errors(self):
        self.invoke('error', 4, '--backend', 'not-a-backend')
        self.invoke('error', 4, '--block', 'invalid')
        self.kernel.unlink()
        self.invoke('error', 4)

    def test_unrolled(self):
        self.ref.write_text(UNROLL_REF)
        self.kernel.write_text(TRITON)
        r = self.invoke('proved', 0, '--block', '64', '--items-per-lane', '2')
        self.assertEqual(r['items_per_lane'], 2)
        self.assertEqual(r['block'], 64)
        self.assertIsNone(r['proof_path'])

    @unittest.skipUnless(shutil.which('clang++'), 'requires Clang')
    def test_cuda_serial(self):
        self.ref.write_text(CASES['rms'][0])
        self.kernel.write_text(RMS)
        r = self.invoke('proved', 0, '--backend', 'cuda', '--width', '37', '--proof', self.proof)
        self.assertIn('N=37', r['assumptions'])
        self.assertIn('serialPrefix', self.proof.read_text())
