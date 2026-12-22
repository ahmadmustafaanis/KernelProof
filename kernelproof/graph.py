"""Typed, operation-independent row expressions and exact executable semantics.

Only trusted AST lowerings construct these nodes. No user identifier, dynamic
attribute or source string is interpreted by the evaluator or sent to Lean.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import random

from .ir import EVAL, require

SCALAR, ROW, KEEP, MATRIX = 'scalar', 'row', 'keep', 'matrix'


@dataclass(frozen=True)
class Expr:
    op: str
    shape: str
    args: tuple = ()
    value: int = 0
    size: int = 1


def input_at(index):
    require(type(index) is int and 0 <= index < 8, 'expected an input slot')
    return Expr('input', MATRIX, value=index)


def literal(value):
    require(type(value) is int and abs(value) <= 32767, 'expected a small integer')
    return Expr('int', SCALAR, value=value)


def _make(op, shape, *args):
    require(all(isinstance(a, Expr) for a in args), 'expected numeric operands')
    size = 1 + sum(a.size for a in args)
    require(size <= 256, 'expanded graph exceeds 256 nodes')
    return Expr(op, shape, args, size=size)


def binary(op, x, y):
    require(op in ('+', '-', '*') and isinstance(x, Expr) and isinstance(y, Expr), 'expected +, - or *')
    shapes = {x.shape, y.shape} - {SCALAR}
    require(ROW not in shapes or len(shapes) == 1,
            'cannot broadcast [M] over another rank; use keepdim=True for row-to-column broadcast')
    shape = next((s for s in (MATRIX, KEEP, ROW) if s in shapes), SCALAR)
    return _make(op, shape, x, y)


def unary(op, x):
    require(isinstance(x, Expr) and op in ('neg', 'abs', 'relu', 'square', 'divN', 'mask'),
            'unsupported unary operation')
    if op == 'square':
        return binary('*', x, x)
    if op == 'mask':
        require(x.shape == MATRIX, 'mask a lane vector')
    return _make(op, x.shape, x)


def reduce_sum(x, keepdim=True):
    require(isinstance(x, Expr) and x.shape == MATRIX, 'reduce a row of lane values')
    return _make('sum', KEEP if keepdim else ROW, x)


def reductions(output):
    """Unique reduction nodes in dependency order, not execution order."""
    seen = {}
    def visit(x):
        for arg in x.args:
            visit(arg)
        if x.op == 'sum':
            seen[x] = None
    visit(output)
    return tuple(seen)


@dataclass(frozen=True)
class Access:
    buffer: int  # positional input, or len(names) for the output
    address: str  # 'cell' = row*N+col; 'row' = row
    guard: str  # 'live' = col < N, 'owner' = one scalar per row


@dataclass(frozen=True)
class Graph:
    backend: str
    names: tuple[str, ...]
    output: Expr
    reads: tuple[Access, ...] = ()
    store: Access | None = None

    def __post_init__(self):
        require(self.backend in ('torch', 'triton', 'cuda') and 1 <= len(self.names) <= 8,
                'expected 1–8 contiguous matrix inputs')
        require(isinstance(self.output, Expr) and self.output.shape != SCALAR, 'a tensor output is required')
        require(len(reductions(self.output)) <= 6, 'at most six distinct sums per graph')
        def check_node(x):
            if x.op == 'input':
                require(0 <= x.value < len(self.names), 'undeclared input')
                if self.backend != 'torch':
                    require(Access(x.value, 'cell', 'live') in self.reads, 'value lacks a guarded read')
            if x.op == 'mask':
                require(self.backend == 'triton', 'tail masks are only defined for padded tile lanes')
            for arg in x.args:
                check_node(arg)
        check_node(self.output)
        if self.backend == 'torch':
            require(self.output.shape != KEEP, 'return [M] or [M,N], not [M,1]')
            return
        for access in self.reads:
            require(0 <= access.buffer < len(self.names) and access.address == 'cell'
                    and access.guard == 'live', 'every read must address its own active input cell')
        expected = ('cell', 'live') if self.output.shape == MATRIX else ('row', 'owner')
        require(self.store == Access(len(self.names), *expected), 'wrong output address, shape or guard')


def compatible(reference, implementation):
    require(reference.backend == 'torch' and implementation.backend in ('cuda', 'triton'), 'wrong graph roles')
    require(len(reference.names) == len(implementation.names), 'wrong number of input buffers')
    require((reference.output.shape == MATRIX) == (implementation.output.shape == MATRIX),
            'output rank mismatch: expected [M,N]' if reference.output.shape == MATRIX else 'output rank mismatch: expected [M]')


def evaluate(graph, columns, block):
    """Interpret one row of the original graph, independently of normalization."""
    require(len(columns) == len(graph.names), 'wrong input count')
    n = len(columns[0])
    require(1 <= n <= block and all(len(col) == n for col in columns), 'invalid row shape')
    extent = block if graph.backend == 'triton' else n

    @lru_cache(None)
    def visit(x):
        if x.op == 'input':
            return tuple(map(Fraction, columns[x.value])) + (Fraction(0),) * (extent-n)
        if x.op == 'int':
            return (Fraction(x.value),)
        left = visit(x.args[0])
        if x.op == 'sum':
            return (sum(left, Fraction(0)),)
        if x.op == 'mask':
            return left[:n] + (Fraction(0),) * (extent-n)
        if x.op == 'neg':
            return tuple(-v for v in left)
        if x.op == 'abs':
            return tuple(abs(v) for v in left)
        if x.op == 'relu':
            return tuple(max(v, Fraction(0)) for v in left)
        if x.op == 'divN':
            return tuple(v/n for v in left)
        right = visit(x.args[1])
        length = max(len(left), len(right))
        if len(left) == 1:
            left *= length
        if len(right) == 1:
            right *= length
        return tuple(map(EVAL[x.op], left, right))

    return visit(graph.output)[:n]


def witness(ref, kernel, block, width):
    compatible(ref, kernel)
    rng = random.Random(128)
    widths = (width,) if width else (1, 2, 3, 7, block-1, block)
    for n in widths:
        for mode in ('zero', 'distinct', 'mixed'):
            inputs = [[0 if mode == 'zero' else (2*q + j%5 - 2 if mode == 'distinct' else rng.randint(-8, 8))
                       for j in range(n)] for q in range(len(ref.names))]
            expected, actual = evaluate(ref, inputs, block), evaluate(kernel, inputs, block)
            for j, (x, y) in enumerate(zip(expected, actual)):
                if x != y:
                    return dict(M=1, N=n, index=[0,j] if ref.output.shape == MATRIX else [0],
                                inputs={name: [row] for name, row in zip(ref.names, inputs)},
                                expected=str(x), actual=str(y))
    return None
