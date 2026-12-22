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
from . import ir, cuda, cuda_rows, cuda_tree, rows, nonlinear, layer, matmul, softmax, flash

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

    @property
    def verified(self):
        return self.status == 'proved'

    def __bool__(self):
        raise TypeError('use .verified or .status explicitly')


def counterexample(ref, kernel, names):
    # A difference at element zero of a singleton input refutes universality.
    k = len(names)
    rng = random.Random(42)
    points = itertools.chain([(v,) * k for v in (0, 1, -1, 2)],
                             itertools.islice(itertools.product((0, 1, -1, 2), repeat=k), 64),
                             (tuple(rng.randrange(-9, 10) for _ in names) for _ in range(32)))
    for xs in points:
        expected, actual = ref.evaluate(xs), kernel.evaluate(xs)
        if expected != actual:
            return dict(N=1, index=0, inputs={n: [v] for n, v in zip(names, xs)},
                        expected=expected, actual=actual)
    return None


def certificate(ref, kernel, block):
    template = Path(__file__).with_name('proof.lean.in').read_text(encoding='utf8')
    return (template.replace('@BLOCK@', str(block)).replace('@LAST@', str(block - 1))
            .replace('@SPEC@', ref.lean('i')).replace('@STORE@', kernel.lean('(addr p l)')))


def prove(source):
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'ELAN_HOME') if k in os.environ}
    env['ELAN_TOOLCHAIN'] = TOOLCHAIN
    with tempfile.TemporaryDirectory() as wd:
        p = subprocess.run(['lean', '--stdin'], input=source, text=True, cwd=wd,
                           capture_output=True, env=env, timeout=20)
    if p.returncode:
        return 'Lean failed: ' + (p.stdout or p.stderr)[:800]
    for theorem in ('safety', 'correct'):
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


def parse_reference(src, width, block, backend='triton'):
    require(backend in ('triton', 'cuda'), 'backend must be triton or cuda')
    require(type(block) is int and block in BLOCKS, f'block must be one of {BLOCKS}')
    require(type(src) is str and src.isascii() and len(src) <= 12000, 'expected ASCII source up to 12000 characters')
    if backend == 'cuda':
        if rows.reduction_reference(src):
            require(width is None or (type(width) is int and 1 <= width <= block), 'width must be in 1..block')
            return rows.RowParser(src, False)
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
        require(width is None or (type(width) is int and 1 <= width <= block),
                'width must be in 1..block')
        return rows.RowParser(src, False)
    require(width is None, 'width is only supported for row operations')
    return Parser(src, False)


def check(torch_code: str, kernel_code: str, *, block: int = 128,
          width: int | None = None, backend: str = 'triton') -> Result:
    """Compare source strings. For row operations width=None means all N in 1..block."""
    contract = cuda.CONTRACT if backend == 'cuda' else CONTRACT
    try:
        r = parse_reference(torch_code, width, block, backend)
        if isinstance(r, Special):
            contract = r.backend.contract(r.ref, block)
            require(type(kernel_code) is str and kernel_code.isascii() and len(kernel_code) <= 12000,
                    'expected ASCII kernel up to 12000 characters')
            if hasattr(r.backend, 'witness'):
                witness = r.backend.witness(r.ref, kernel_code)
                if witness is not None:
                    return Result('disproved', 'Output differs under exact arithmetic', block,
                                  witness, assumptions=contract)
            proof = r.backend.certificate(r.ref, kernel_code, block)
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
                summary = ir.execute(kernel, block)
                kernel = summary.outputs[0].value
                witness = counterexample(ref, kernel, r.inputs)
            if witness is not None:
                return Result('disproved', 'Output differs under exact arithmetic', block,
                              witness, assumptions=contract)
            if is_row:
                builder = cuda_tree if backend == 'cuda' else rows
                proof = builder.certificate(ref, kernel, block, width)
            else:
                proof = certificate(ref, kernel, block)
                if backend == 'cuda':
                    proof = proof.replace('A lane performs', 'A CUDA thread performs')
        error = prove(proof)
    except (SyntaxError, RecursionError, ValueError, OverflowError) as exc:
        return Result('unsupported', str(exc)[:500], block, assumptions=contract)
    except (OSError, subprocess.SubprocessError) as exc:
        error = f'Verification backend unavailable: {exc}'
    if error:
        return Result('inconclusive', error, block, assumptions=contract)
    return Result('proved', 'Lean verified safety, unique coverage and all stored values',
                  block, proof=proof, assumptions=contract)
