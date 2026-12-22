import json
import math
import unittest

from examples.demo import REFERENCE, KERNEL, WRONG
from examples.hierarchy import rms_capture
from examples.rows import CASES
from examples.unrolled import TRITON, REFERENCE as UNROLL
from kernelproof import check, Observation


class EvidenceTests(unittest.TestCase):
    def test_independent_outcomes(self):
        r = check(REFERENCE, KERNEL)
        self.assertTrue(r.verified)
        bits, accuracy, stress = (r.levels[k] for k in ('L5','L6','L7'))
        self.assertEqual(bits.evidence, 'rounded_ir')
        self.assertEqual(bits.status, 'tested_fail')
        self.assertEqual(bits.metrics['count'], 32)
        self.assertGreater(bits.metrics['bit_mismatches'], 0)
        self.assertEqual(accuracy.status, 'tested_pass')
        self.assertEqual(accuracy.metrics['tolerance_failures'], 0)
        self.assertEqual(stress.status, 'tested_fail')
        self.assertEqual(stress.metrics['example']['label'], 'large neighbors')
        self.assertEqual(r.levels['L8'].status, 'not_checked')

    def test_zero_tolerance(self):
        result = check(REFERENCE, KERNEL, rtol=0., atol=0.)
        self.assertTrue(result.verified)
        self.assertEqual(result.levels['L6'].status, 'tested_fail')
        self.assertEqual(result.levels['L6'].metrics['tolerance_failures'],
                         result.levels['L5'].metrics['bit_mismatches'])

    def test_same_operands_and_signed_zero(self):
        ref = 'def negate(x): return -x'
        kernel = '''@triton.jit
def neg(X, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X+i, mask=i<N)
    tl.store(Out+i, 0-a, mask=i<N)'''
        r = check(ref, kernel, dtype='float16')
        self.assertTrue(r.verified, r.message)
        self.assertGreater(r.levels['L7'].metrics['signed_zero_mismatches'], 0)
        self.assertEqual(r.levels['L7'].status, 'tested_pass')

    def test_every_unrolled_slot(self):
        r = check(UNROLL, TRITON, items_per_lane=2, dtype='float64')
        self.assertEqual(r.levels['L5'].metrics['count'], 64)
        example = r.levels['L5'].metrics['example']
        self.assertEqual(example['slot'], 1)
        self.assertEqual(example['N'], 129)

    def test_no_proxy_for_missing_observations(self):
        for r in (check(*CASES['rms']), check(REFERENCE, KERNEL, dtype=None), check(REFERENCE, 'bad')):
            for key in ('L5', 'L6', 'L7', 'L8'):
                self.assertEqual(r.levels[key].status, 'not_checked')

    def test_recorded_rms_outputs(self):
        r = rms_capture()
        self.assertEqual(r.status, 'disproved')
        self.assertEqual(r.levels['L2'].status, 'proved')
        self.assertEqual(r.levels['L3'].status, 'proved')
        self.assertIn('stagesSafe', r.layout_proof)
        self.assertEqual(r.levels['L5'].status, 'tested_fail')
        self.assertEqual(r.levels['L6'].status, 'tested_pass')
        self.assertEqual(r.levels['L7'].status, 'tested_fail')
        self.assertEqual(r.levels['L7'].evidence, 'caller_outputs')
        self.assertEqual(r.levels['L7'].metrics['example']['label'], 'x=0.001')

    def test_determinism_is_observed_not_assumed(self):
        obs = Observation([1.0, 0.0], [1.0, 0.0], repeats=[[1.,0.],[1.,-0.]])
        r = check(REFERENCE, WRONG, observations=[obs])
        self.assertEqual(r.status, 'disproved')  # outputs cannot overrule a witness
        self.assertEqual(r.levels['L5'].status, 'tested_pass')
        self.assertEqual(r.levels['L8'].status, 'tested_fail')
        self.assertEqual(r.levels['L8'].metrics['changed'], 1)
        obs = Observation([1.], [1.], repeats=[[1.],[1.]])
        r = check(REFERENCE, KERNEL, observations=[obs])
        self.assertEqual(r.levels['L8'].status, 'tested_pass')
        self.assertEqual(r.levels['L7'].status, 'not_checked')

    def test_stress_detects_nonfinite_even_on_matching_infinities(self):
        r = check(REFERENCE, KERNEL, observations=[Observation([math.inf],[math.inf], stress=True)])
        self.assertEqual(r.levels['L6'].status, 'not_checked')
        self.assertEqual(r.levels['L7'].status, 'tested_fail')
        json.dumps(r.levels['L7'].as_dict(), allow_nan=False)

    def test_bad_options(self):
        for options in [dict(dtype='int8'), dict(atol=-1.), dict(rtol=math.nan),
                        dict(observations=[]), dict(observations=[Observation([1.], [1.,2.])]),
                        dict(observations=[Observation([1.], [1.], repeats=[[1.,2.]])]),
                        dict(observations=[Observation([1.],[1.])], dtype=None)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                check(REFERENCE, KERNEL, **options)
