"""Bounded scalar IR probes and caller-supplied measurements, never source execution."""
from dataclasses import dataclass, field
import math
import random

from .ir import EVAL
from .metrics import compare, quantize, safe_float
from .report import Level


@dataclass(frozen=True)
class Observation:
    """One reference/candidate output pair, optionally with identical-input reruns."""
    expected: list[float]
    actual: list[float]
    repeats: list[list[float]] = field(default_factory=list)
    stress: bool = False
    label: str = ''


def evaluate(expr, xs, dtype):
    if expr.op == 'input':
        return xs[expr.left]
    if expr.op == 'int':
        return quantize(expr.left, dtype)
    lhs = evaluate(expr.left, xs, dtype)
    if expr.op == 'neg':
        return -lhs
    rhs = evaluate(expr.right, xs, dtype)
    return quantize(EVAL[expr.op](lhs, rhs), dtype)


def probes(ref, summary, names, dtype):
    """Exercise each store on constant vectors; no dependence on GPU availability."""
    rng = random.Random(42)
    eps, tiny, large = {'float16': (2.**-10, 2.**-24, 2.**6),
                        'float32': (2.**-23, 2.**-149, 2.**62),
                        'float64': (2.**-52, 2.**-1074, 2.**510)}[dtype]
    ordinary = [(rng.uniform(-4., 4.), rng.uniform(-4., 4.)) for _ in range(32)]
    stress = [('signed zero', 0., -0.), ('subnormal', tiny, -tiny),
              ('near zero', eps, -2*eps), ('cancellation', 1+eps, 1.),
              ('opposite signs', 1+eps, -1.), ('mixed scales', large, tiny),
              ('large neighbors', large*(1.25+eps), large*1.25), ('equal inputs', 1., 1.)]
    for label, x, y in [('ordinary', a, b) for a, b in ordinary] + stress:
        xs = [quantize(v, dtype) for v in [x, y] + [rng.uniform(-4., 4.) for _ in names[2:]]][:len(names)]
        expected = evaluate(ref, xs, dtype)
        for slot, store in enumerate(summary.outputs):
            actual = evaluate(store.value, xs, dtype)
            meta = dict(slot=slot, index=store.address.bias, N=store.address.bias+1,
                        constant_inputs=dict(zip(names, xs)))
            yield Observation([expected], [actual], stress=label != 'ordinary', label=label), meta


def validate(dtype, atol, rtol, observations):
    if dtype is None:
        if observations is not None:
            raise ValueError('observations require a dtype')
        return
    # Validate options even if no source can be lowered.
    compare([0.], [0.], dtype=dtype, atol=atol, rtol=rtol)
    if observations is not None:
        if type(observations) not in (tuple, list) or not observations:
            raise ValueError('observations must be a nonempty sequence of Observation objects')
        for case in observations:
            if (not isinstance(case, Observation) or type(case.stress) is not bool
                    or type(case.label) is not str or type(case.repeats) is not list):
                raise ValueError('invalid Observation')
            compare(case.expected, case.actual, dtype=dtype, atol=atol, rtol=rtol)
            for repeat in case.repeats:
                compare(case.actual, repeat, dtype=dtype, atol=atol, rtol=rtol)


def findings(cases, evidence, dtype, atol, rtol):
    """Keep ordinary comparisons, stress probes and repeated runs separate."""
    options = dict(dtype=dtype, atol=atol, rtol=rtol)
    batches = {False: ([], [], []), True: ([], [], [])}
    repeat_count = changed = 0
    first_change = None
    for number, (case, meta) in enumerate(cases):
        x, y, spans = batches[case.stress]
        spans.append((len(x), number, case.label, meta))
        x.extend(case.expected)
        y.extend(case.actual)
        for repeat, extra in enumerate(case.repeats):
            delta = compare(case.actual, extra, **options)
            repeat_count += 1
            if delta['bit_mismatches']:
                changed += 1
                if first_change is None:
                    first_change = dict(case=number, label=case.label, repeat=repeat,
                                        index=delta['first_bit_mismatch'])

    def tested(fail):
        return 'tested_fail' if fail else 'tested_pass'

    levels = {}
    for stressful, (x, y, spans) in batches.items():
        if not x:
            continue
        m = compare(x, y, **options)

        def example(index):
            if index is None:
                return None
            start, number, label, meta = next(s for s in reversed(spans) if s[0] <= index)
            return dict(case=number, label=label, element=index-start,
                        expected=safe_float(quantize(x[index], dtype)),
                        actual=safe_float(quantize(y[index], dtype)), **meta)

        n = m['count']
        if not stressful:
            mismatch = m['bit_mismatches']
            bits = {k: m[k] for k in ('count', 'bit_mismatches', 'first_bit_mismatch', 'signed_zero_mismatches')}
            levels['L5'] = Level('Bitwise equivalence', tested(mismatch), evidence,
                                 f'{mismatch}/{n} ordinary {dtype} encodings differ.',
                                 dict(bits, dtype=dtype, example=example(m['first_bit_mismatch'])))
            levels['L6'] = Level('Numerical accuracy', tested(m['tolerance_failures']), evidence,
                                 f"{m['tolerance_failures']}/{n} ordinary values outside tolerance. Max abs={m['max_abs_error']}, "
                                 f"max rel={m['max_rel_error']}, "
                                 f"max ULP={m['max_ulp']}, RMSE={m['rmse']}.",
                                 dict(m, **options, example=example(m['first_tolerance_failure'])))
        else:
            failed = m['tolerance_failures'] or m['nonfinite_outputs']
            index = m['first_tolerance_failure']
            if index is None and failed:
                index = next(i for i, v in enumerate(y) if not math.isfinite(quantize(v, dtype)))
            levels['L7'] = Level('Numerical stability', tested(failed), evidence,
                                 f"Stress probes: {m['tolerance_failures']}/{n} outside tolerance, "
                                 f"{m['nonfinite_outputs']} nonfinite outputs.",
                                 dict(m, **options, example=example(index)))
    if repeat_count:
        levels['L8'] = Level('Determinism', tested(changed), evidence,
                             f'{changed}/{repeat_count} repeated outputs changed bits in {dtype}.',
                             dict(dtype=dtype, repeats=repeat_count, changed=changed, example=first_change))
    return levels
