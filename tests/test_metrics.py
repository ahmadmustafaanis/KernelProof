"""IEEE sample metrics, including cases where arithmetic in float64 loses evidence."""
import json
import math
import struct
import sys
import unittest

from kernelproof.metrics import bits, compare, quantize, safe_float


def metrics(expected, actual, dtype='float64', atol=0.0, rtol=0.0):
    result = compare(expected, actual, dtype=dtype, atol=atol, rtol=rtol)
    json.dumps(result, allow_nan=False)
    return result


class EncodingTests(unittest.TestCase):
    def test_encoding_and_round_to_even(self):
        for dtype, one, sign, step in [('float16', 0x3c00, 1 << 15, 2.0**-10),
                                       ('float32', 0x3f800000, 1 << 31, 2.0**-23),
                                       ('float64', 0x3ff0000000000000, 1 << 63, 2.0**-52)]:
            with self.subTest(dtype=dtype):
                self.assertEqual(bits(1.0, dtype), one)
                self.assertEqual(bits(-0.0, dtype), sign)
                self.assertEqual(bits(-1.0 - step, dtype), sign + one + 1)
                self.assertEqual(quantize(1.0 + step, dtype), 1.0 + step)
                if dtype != 'float64':
                    self.assertEqual(quantize(1.0 + step / 2, dtype), 1.0)
                    self.assertEqual(quantize(1.0 + 1.5 * step, dtype), 1.0 + 2 * step)
                    self.assertEqual(metrics([1.0], [1.0 + step / 2], dtype)['bit_mismatches'], 0)

    def test_overflow(self):
        for dtype, too_big in [('float16', 65520.0), ('float32', 2.0**128)]:
            self.assertEqual(quantize(too_big, dtype), math.inf)
            self.assertEqual(quantize(-too_big, dtype), -math.inf)
            self.assertEqual(bits(-too_big, dtype), bits(-math.inf, dtype))
            self.assertEqual(metrics([1.0], [too_big], dtype)['nonfinite_outputs'], 1)

    def test_strict_json_scalars(self):
        values = [safe_float(x) for x in (-0.0, 1.25, math.nan, math.inf, -math.inf)]
        self.assertEqual(json.loads(json.dumps(values, allow_nan=False)),
                         [-0.0, 1.25, 'NaN', 'Infinity', '-Infinity'])
        self.assertEqual(math.copysign(1, values[0]), -1)


class ComparisonTests(unittest.TestCase):
    def test_inclusive_absolute_plus_reference_relative_tolerance(self):
        result = metrics([1.0, 4.0, -4.0], [1.0, 5.0, -5.125], atol=0.5, rtol=0.125)
        self.assertEqual(result['count'], 3)
        self.assertEqual(result['bit_mismatches'], 2)
        self.assertEqual(result['first_bit_mismatch'], 1)
        self.assertEqual(result['tolerance_failures'], 1)
        self.assertEqual(result['first_tolerance_failure'], 2)
        self.assertEqual(result['max_abs_error'], 1.125)
        self.assertEqual(result['max_rel_error'], 1.125 / 4)
        self.assertAlmostEqual(result['rmse'], math.sqrt((1 + 1.125**2) / 3))

    def test_signed_zero_and_zero_reference(self):
        result = metrics([0.0, -0.0], [-0.0, 0.0])
        self.assertEqual(result['bit_mismatches'], 2)
        self.assertEqual(result['signed_zero_mismatches'], 2)
        self.assertEqual(result['first_bit_mismatch'], 0)
        self.assertIsNone(result['first_tolerance_failure'])
        for key in ('max_ulp', 'max_abs_error', 'max_rel_error', 'rmse', 'tolerance_failures'):
            self.assertEqual(result[key], 0)
        self.assertEqual(metrics([-0.0], [math.ulp(0.0)])['max_rel_error'], 'Infinity')

    def test_ulp_steps_across_zero_and_binade_boundaries(self):
        for direction in (math.inf, -math.inf):
            for x in (-1.0, -0.0, 0.0, 1.0):
                self.assertEqual(metrics([x], [math.nextafter(x, direction)])['max_ulp'], 1)
        for dtype, smallest in [('float16', 2.0**-24), ('float32', 2.0**-149),
                                ('float64', math.ulp(0.0))]:
            self.assertEqual(bits(smallest, dtype), 1)
            result = metrics([-smallest], [smallest], dtype)
            self.assertEqual(result['max_ulp'], 2)
            self.assertEqual(result['max_rel_error'], 2.0)
            self.assertEqual(result['rmse'], 2 * smallest)

    def test_nonfinite_pairs_do_not_hide_finite_errors(self):
        result = metrics([math.nan, math.inf, -math.inf, 0.0, math.inf, 2.0],
                         [math.nan, math.inf, math.inf, -math.inf, 4.0, 1.0])
        self.assertEqual(result['nonfinite_outputs'], 4)
        self.assertEqual(result['nan_mismatches'], 1)
        self.assertEqual(result['infinity_mismatches'], 3)
        self.assertEqual(result['bit_mismatches'], 4)
        self.assertEqual(result['first_bit_mismatch'], 2)
        self.assertEqual(result['tolerance_failures'], 5)
        self.assertEqual(result['first_tolerance_failure'], 0)
        self.assertEqual(result['finite_pairs'], 1)
        self.assertEqual(result['rmse'], 1.0)
        self.assertEqual(result['max_rel_error'], 0.5)

    def test_nan_payloads_and_no_finite_pairs(self):
        other_nan = struct.unpack('>d', bytes.fromhex('7ff8000000000001'))[0]
        result = metrics([math.nan, math.inf], [other_nan, math.nan])
        self.assertEqual(result['bit_mismatches'], 2)
        self.assertEqual(result['nan_mismatches'], 2)
        self.assertEqual(result['infinity_mismatches'], 0)
        for key in ('max_ulp', 'max_abs_error', 'max_rel_error', 'rmse'):
            self.assertIsNone(result[key])
        result = metrics([-math.inf], [-math.inf])
        self.assertIsNone(result['first_bit_mismatch'])
        self.assertIsNone(result['first_tolerance_failure'])

    def test_overflowing_subtraction_and_threshold(self):
        big = sys.float_info.max
        result = metrics([big, 0.0, 0.0, 0.0], [-big, 0.0, 0.0, 0.0], rtol=1.5)
        self.assertEqual(result['max_abs_error'], 'Infinity')
        self.assertEqual(result['max_rel_error'], 2.0)
        self.assertEqual(result['tolerance_failures'], 1)
        self.assertEqual(result['rmse'], big)
        result = metrics([big], [-big], rtol=2.0)
        self.assertEqual(result['tolerance_failures'], 0)
        self.assertEqual(result['rmse'], 'Infinity')
        self.assertEqual(metrics([math.ulp(0.0)], [big])['max_rel_error'], 'Infinity')

    def test_tiny_and_large_rmse(self):
        for x in (math.ulp(0.0), 1e-200, 1e200, sys.float_info.max):
            self.assertEqual(metrics([0.0] * 3, [x] * 3)['rmse'], x)
        tiny = math.ulp(0.0)
        # 0.75 * tiny rounds up to tiny in binary64, but is strictly below it.
        self.assertEqual(metrics([tiny], [0.0], rtol=0.75)['tolerance_failures'], 1)

    def test_bad_shapes(self):
        for left, right in [([], []), ([1.0], []), ([1.0], [1.0, 2.0]),
                            ([[1.0]], [[1.0]]), ('1', '1'), ([1.0], [True])]:
            with self.assertRaises(ValueError):
                metrics(left, right)

    def test_bad_dtype_or_tolerances(self):
        for dtype in ('float', 'fp16', None, []):
            for fn in (quantize, bits):
                with self.assertRaises(ValueError):
                    fn(1.0, dtype)
            with self.assertRaises(ValueError):
                metrics([1.0], [1.0], dtype)
        for tolerance in (-1.0, math.nan, math.inf, -math.inf, None, True, '0'):
            for key in ('atol', 'rtol'):
                with self.assertRaises(ValueError):
                    metrics([1.0], [1.0], **{key: tolerance})
