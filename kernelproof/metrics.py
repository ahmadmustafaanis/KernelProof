"""CPU comparisons of samples rounded to a specified IEEE binary format."""
import math
import struct
import sys


_FORMATS = {'float16': struct.Struct('>e'), 'float32': struct.Struct('>f'),
            'float64': struct.Struct('>d')}


def _format(dtype):
    if not isinstance(dtype, str) or dtype not in _FORMATS:
        raise ValueError('dtype must be float16, float32 or float64')
    return _FORMATS[dtype]


def _pack(x, fmt):
    if type(x) not in (float, int):
        raise ValueError('expected a real scalar')
    try:
        return fmt.pack(float(x))
    except OverflowError:
        return fmt.pack(-math.inf if x < 0 else math.inf)


def quantize(x: float, dtype: str) -> float:
    """Round to dtype, returning signed infinity on overflow."""
    fmt = _format(dtype)
    return fmt.unpack(_pack(x, fmt))[0]


def bits(x: float, dtype: str) -> int:
    """Unsigned bits of x as encoded by struct (including any NaN conversion)."""
    return int.from_bytes(_pack(x, _format(dtype)), 'big')


def safe_float(x: float) -> float | str:
    """Represent special values as strings for strict JSON witnesses."""
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return '-Infinity' if x < 0 else 'Infinity'
    return x


def _tolerance(x):
    if type(x) in (float, int) and 0 <= x <= sys.float_info.max:
        return float(x)
    raise ValueError('atol and rtol must be finite and nonnegative')


def _rank(encoded, sign):
    # Negate the magnitude of negative encodings; both zeros have rank 0.
    word = int.from_bytes(encoded, 'big')
    return sign - word if word & sign else word


# Every finite binary64 value is an integer multiple of 2**-1074. In these
# units subtraction, the tolerance decision and the sum of squares are exact,
# even for opposite extremes or differences of one subnormal step.
_SCALE = 1074


def _units(x):
    n, d = x.as_integer_ratio()
    return n << (_SCALE - (d.bit_length() - 1))


def _ratio(n, d):
    if not d:
        return math.inf
    try:
        return n / d
    except OverflowError:
        return math.inf


def _rmse(squares, count):
    # Remove an even power of two before converting the mean to binary64.
    shift = max(0, (squares.bit_length() - count.bit_length()) // 2)
    root = math.sqrt(squares / (count << (2 * shift)))
    try:
        return math.ldexp(root, shift - _SCALE)
    except OverflowError:
        return math.inf


def compare(expected: list[float], actual: list[float], *, dtype: str,
            atol: float, rtol: float) -> dict:
    """Compare flat lists after rounding both to dtype. First indices are zero-based.

    Finite pairs pass iff |actual-reference| <= atol + rtol*|reference|.
    Errors and ULPs summarize finite pairs only (null if none); relative error
    at zero is zero on equality, otherwise infinite. Only like-signed infinities
    pass among nonfinite pairs. Any NaN counts as a NaN mismatch, even if its
    bits match, and takes precedence over an infinity mismatch.
    """
    fmt = _format(dtype)
    if (not isinstance(expected, list) or not isinstance(actual, list)
            or not expected or len(expected) != len(actual)):
        raise ValueError('expected and actual must be nonempty flat lists of equal length')
    num, den = _tolerance(rtol).as_integer_ratio()
    absolute = _units(_tolerance(atol)) * den
    sign = 1 << (8 * fmt.size - 1)
    finite = nonfinite = nans = infinities = signed_zeros = 0
    mismatches = failures = max_abs = max_ulp = squares = 0
    max_rel = 0.0
    first_bit = first_failure = None
    for index, (ref, out) in enumerate(zip(expected, actual)):
        rb, ob = _pack(ref, fmt), _pack(out, fmt)
        r, a = fmt.unpack(rb)[0], fmt.unpack(ob)[0]
        if rb != ob:
            mismatches += 1
            if first_bit is None:
                first_bit = index
        nonfinite += not math.isfinite(a)
        if math.isnan(r) or math.isnan(a):
            nans += 1
        elif math.isinf(r) or math.isinf(a):
            if r == a:
                continue
            infinities += 1
        else:
            finite += 1
            if r == a:
                signed_zeros += rb != ob
                continue
            reference = _units(r)
            delta = abs(_units(a) - reference)
            squares += delta * delta
            max_abs = max(max_abs, delta)
            max_rel = max(max_rel, _ratio(delta, abs(reference)))
            distance = _rank(rb, sign) - _rank(ob, sign)
            max_ulp = max(max_ulp, abs(distance))
            if delta * den <= absolute + num * abs(reference):
                continue
        failures += 1
        if first_failure is None:
            first_failure = index

    return {
        'count': len(expected), 'finite_pairs': finite,
        'bit_mismatches': mismatches, 'tolerance_failures': failures,
        'max_abs_error': safe_float(_ratio(max_abs, 1 << _SCALE)) if finite else None,
        'max_rel_error': safe_float(max_rel) if finite else None,
        'max_ulp': max_ulp if finite else None,
        'rmse': safe_float(_rmse(squares, finite)) if finite else None,
        'nonfinite_outputs': nonfinite, 'nan_mismatches': nans,
        'infinity_mismatches': infinities, 'signed_zero_mismatches': signed_zeros,
        'first_bit_mismatch': first_bit, 'first_tolerance_failure': first_failure,
    }
