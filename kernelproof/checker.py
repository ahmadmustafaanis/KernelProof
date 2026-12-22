"""Verification entry point and Lean backend."""
from dataclasses import dataclass, field
import ast
import itertools
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
from typing import Literal

from .frontend import Parser, require
from .composition import Composed, row_reference
from . import graph, graph_proof
from .report import Level, format_summary, static_levels
from . import numerics, ir, cuda, cuda_rows, cuda_tree, rows, nonlinear, layer, matmul, softmax, flash

CONTRACT = ('Exact commutative-ring arithmetic, not IEEE floats. Equal contiguous 1-D '
            'tensors, 1 <= N <= 2147482624, disjoint buffers, inputs in positional '
            'order then fresh output, N, BLOCK; grid=(ceil(N/BLOCK),).')
TOOLCHAIN = 'leanprover/lean4:v4.37.1'
BLOCKS = (32, 64, 128, 256, 512, 1024)


@dataclass(frozen=True)
class Result:
    status: Literal['proved', 'disproved', 'unsupported', 'inconclusive']
    message: str
    block: int
    witness: dict | None = None
    proof: str | None = field(default=None, repr=False)
    assumptions: str = CONTRACT
    items_per_lane: int = 1
    levels: dict[str, Level] = field(default_factory=dict, repr=False)
    layout_proof: str | None = field(default=None, repr=False)

    def summary(self):
        """Return the human-readable evidence report; use .levels for structured data."""
        return format_summary(self)

    @property
    def verified(self):
        return self.status == 'proved'

    def __bool__(self):
        raise TypeError('use .verified or .status explicitly')


def counterexample(ref, kernel, names, index=0):
    # For a later store choose the first length at which its lane zero is live.
    k = len(names)
    rng = random.Random(42)
    points = itertools.chain([(v,) * k for v in (0, 1, -1, 2)],
                             itertools.islice(itertools.product((0, 1, -1, 2), repeat=k), 64),
                             (tuple(rng.randrange(-9, 10) for _ in names) for _ in range(32)))
    for xs in points:
        expected, actual = ref.evaluate(xs), kernel.evaluate(xs)
        if expected != actual:
            if index:
                return dict(N=index+1, index=index, constant_inputs=dict(zip(names, xs)),
                            expected=expected, actual=actual)
            return dict(N=1, index=0, inputs={n: [v] for n, v in zip(names, xs)},
                        expected=expected, actual=actual)
    return None


def certificate(ref, kernel, block):
    template = Path(__file__).with_name('proof.lean.in').read_text(encoding='utf8')
    return (template.replace('@BLOCK@', str(block)).replace('@LAST@', str(block - 1))
            .replace('@SPEC@', ref.lean('i')).replace('@STORE@', kernel.lean('(addr p l)')))


def prove(source, theorems=('safety', 'correct')):
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'ELAN_HOME') if k in os.environ}
    env['ELAN_TOOLCHAIN'] = TOOLCHAIN
    with tempfile.TemporaryDirectory() as wd:
        p = subprocess.run(['lean', '--stdin'], input=source, text=True, cwd=wd,
                           capture_output=True, env=env, timeout=20)
    if p.returncode:
        return 'Lean failed: ' + (p.stdout or p.stderr)[:800]
    for theorem in theorems:
        m = re.search(rf"^'{theorem}' depends on axioms: \[([^\]]*)\]$", p.stdout, re.M)
        if not m or not set(m[1].split(', ')) <= {'propext', 'Classical.choice', 'Quot.sound'}:
            return 'missing or unexpected Lean axiom report'
    return None


# Routing is only a hint; every backend must validate both entire programs.
ROUTES = {'stack': nonlinear, 'silu': nonlinear, 'sigmoid': nonlinear,
          'layer_norm': layer, 'matmul': matmul, 'mm': matmul, 'softmax': softmax,
          'scaled_dot_product_attention': flash}


@dataclass(frozen=True)
class Special:
    backend: object
    ref: object

    def parse(self):
        return self.ref


def parse_reference(src, width, block, backend='triton', items_per_lane=1):
    require(type(items_per_lane) is int and 1 <= items_per_lane <= 4, 'items_per_lane must be 1..4')
    parsed = _reference(src, width, block, backend)
    require(items_per_lane == 1 or type(parsed) is Parser, 'unrolling supports polynomial pointwise kernels only')
    return parsed


def _reference(src, width, block, backend):
    require(backend in ('triton', 'cuda'), 'backend must be triton or cuda')
    require(type(block) is int and block in BLOCKS, f'block must be one of {BLOCKS}')
    require(type(src) is str and src.isascii() and len(src) <= 12000, 'expected ASCII source up to 12000 characters')
    if backend == 'cuda':
        if rows.reduction_reference(src):
            return row_reference(src, backend, block, width)
        require(width is None, 'CUDA pointwise kernels have no row width')
        return Parser(src, False)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.MatMult):
            require(width is None, 'width only applies to reductions and RMSNorm')
            return Special(matmul, matmul.parse_reference(src))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ROUTES:
            require(width is None, 'width only applies to reductions and RMSNorm')
            backend = ROUTES[node.func.attr]
            return Special(backend, backend.parse_reference(src))
    if rows.reduction_reference(src):
        return row_reference(src, backend, block, width)
    require(width is None, 'width is only supported for row operations')
    return Parser(src, False)


def layout_certificate(ref, summary, kernel, block, width):
    """Check geometry on its own merits, never using the disputed value."""
    if summary is not None:
        source = (ir.unrolled_certificate(ref, summary) if len(summary.outputs) > 1
                  else certificate(ref, summary.outputs[0].value, summary.block))
        geometry, marker, _ = source.partition('open Lean.Grind')
        if not marker:
            return None
    elif isinstance(kernel, graph.Graph):
        geometry = graph_proof.geometry(kernel, block, width)
    elif isinstance(kernel, ir.Row):
        geometry = rows.layout(kernel, block, width)
    else:
        return None
    partial = geometry + '#print axioms safety\n#print axioms coverage\n'
    try:
        return partial if prove(partial, ('safety', 'coverage')) is None else None
    except (OSError, subprocess.SubprocessError):
        # A missing Lean binary never invalidates a concrete arithmetic witness.
        return None


def check(torch_code: str, kernel_code: str, *, block: int = 128,
          width: int | None = None, backend: str = 'triton', items_per_lane: int = 1,
          dtype: str | None = 'float32', atol: float = 1e-6, rtol: float = 1e-5,
          observations: list[numerics.Observation] | None = None) -> Result:
    """Compare source strings. Numerical tests never change the exact verdict.

    By default, pointwise programs get rounded-IR probes. Pass dtype=None
    for static checks only, or observations to analyze captured outputs instead.
    """
    numerics.validate(dtype, atol, rtol, observations)
    captured = (numerics.findings(((case, {}) for case in observations), 'caller_outputs', dtype, atol, rtol)
                if observations is not None else None)
    contract = cuda.CONTRACT if backend == 'cuda' else CONTRACT
    lowered = False
    summary = None
    ref = kernel = None

    def finish(status, message, *, witness=None, proof=None):
        partial = None
        if status == 'disproved':
            partial = layout_certificate(ref, summary, kernel, block, width)
        levels = static_levels(status, lowered, partial is not None)
        if captured is not None:
            levels.update(captured)
        elif dtype is not None and lowered and summary is not None:
            cases = numerics.probes(ref, summary, r.inputs, dtype)
            levels.update(numerics.findings(cases, 'rounded_ir', dtype, atol, rtol))
        return Result(status, message, block, witness, proof, contract, items_per_lane, levels, partial)

    try:
        r = parse_reference(torch_code, width, block, backend, items_per_lane)
        if items_per_lane > 1:
            tile = block * items_per_lane
            contract = (f'Exact arithmetic, not IEEE. Contiguous disjoint 1-D inputs then fresh output, '
                        f'1 <= N <= {ir.length_bound(block, items_per_lane)}. {backend}: '
                        f'{items_per_lane} outputs/lane, {block} lanes, 1-D grid ceil(N/{tile}).')
        if isinstance(r, Composed):
            contract = r.contract(block, width)
            ref, kernel = r.reference, r.lower(kernel_code)
            lowered = True
            witness = graph.witness(ref, kernel, block, width)
            if witness is not None:
                return finish('disproved', 'Row graphs disagree under exact arithmetic', witness=witness)
            proof = graph_proof.certificate(ref, kernel, block, width)
        elif isinstance(r, Special):
            contract = r.backend.contract(r.ref, block)
            require(type(kernel_code) is str and kernel_code.isascii() and len(kernel_code) <= 12000,
                    'expected ASCII kernel up to 12000 characters')
            if hasattr(r.backend, 'witness'):
                witness = r.backend.witness(r.ref, kernel_code)
                if witness is not None:
                    lowered = True
                    return finish('disproved', 'Output differs under exact arithmetic', witness=witness)
            proof = r.backend.certificate(r.ref, kernel_code, block)
            lowered = True
        else:
            is_row = isinstance(r, rows.RowParser)
            if is_row:
                scope = f'N={width}' if width else '1 <= N <= BLOCK'
                launch = (f'int N. CUDA float arrays, BLOCK={block}, blockDim=(BLOCK,1,1), gridDim=(M,1,1). '
                          'Scratch is block-local; each __syncthreads publishes a complete snapshot.'
                          if backend == 'cuda' else 'N, BLOCK; grid=(M,).')
                contract = ('Exact reals; rsqrt=1/sqrt, decimal epsilon, no IEEE semantics. '
                            f'Contiguous X[M,N], optional W[N], {scope}, M >= 1, '
                            'M*N + BLOCK <= 2^31. Disjoint buffers, inputs then fresh output, '
                            f'{launch} Reductions return [M], RMSNorm [M,N].')
            ref = r.parse()
            if backend == 'cuda':
                if is_row:
                    kernel = cuda_rows.RowKernel(kernel_code, len(r.inputs), block, width).lower()
                else:
                    kernel = cuda.Pointwise(kernel_code, len(r.inputs)).lower()
            else:
                k = rows.RowParser(kernel_code, True, width == block) if is_row else Parser(kernel_code, True)
                require(len(r.inputs) == len(k.inputs), 'wrong number of input pointers')
                kernel = k.parse() if is_row else k.lower()
            if is_row:
                require(ref.rms == kernel.rms, 'wrong output shape; expected ' + ('[M,N]' if ref.rms else '[M]'))
                witness = rows.witness(ref, kernel, r.inputs, block, width)
            else:
                summary = ir.execute(kernel, block, items_per_lane)
                for store in summary.outputs:
                    witness = counterexample(ref, store.value, r.inputs, store.address.bias)
                    if witness is not None:
                        break
            lowered = True
            if witness is not None:
                return finish('disproved', 'Output differs under exact arithmetic', witness=witness)
            if is_row:
                require(kernel.schedule != ir.Schedule.LOGICAL, 'missing reduction schedule')
                builder = cuda_tree if backend == 'cuda' else rows
                proof = builder.certificate(ref, kernel, block, width)
            elif items_per_lane > 1:
                proof = ir.unrolled_certificate(ref, summary)
            else:
                proof = certificate(ref, summary.outputs[0].value, block)
                if backend == 'cuda':
                    proof = proof.replace('A lane performs', 'A CUDA thread performs')
        error = prove(proof)
    except (SyntaxError, RecursionError, ValueError, OverflowError, MemoryError) as exc:
        return finish('unsupported', str(exc)[:500])
    except (OSError, subprocess.SubprocessError) as exc:
        error = f'Verification backend unavailable: {exc}'
    if error:
        return finish('inconclusive', error)
    return finish('proved', 'Lean verified safety, unique coverage and all stored values', proof=proof)
