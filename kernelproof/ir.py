"""Internal numeric and effect IR. Only the source front ends construct programs."""
from dataclasses import dataclass, field
import operator


class Unsupported(ValueError):
    pass


def require(condition, message, node=None):
    if not condition:
        line = getattr(node, 'lineno', None)
        raise Unsupported(f'line {line}: {message}' if line else message)


EVAL = {'+': operator.add, '-': operator.sub, '*': operator.mul}


@dataclass(frozen=True)
class Value:
    op: str
    left: object
    right: object = None
    size: int = 1
    tensor: bool = True

    def evaluate(self, xs):
        if self.op == 'input':
            return xs[self.left]
        if self.op == 'int':
            return self.left
        return EVAL[self.op](self.left.evaluate(xs), self.right.evaluate(xs))

    def lean(self, index):
        if self.op == 'input':
            return f'(xs {self.left} {index})'
        if self.op == 'int':
            return str(self.left)
        require(self.op in EVAL, 'unresolved operation in proof expression')
        return f'({self.left.lean(index)} {self.op} {self.right.lean(index)})'


def binary(op, x, y, node):
    require(isinstance(x, Value) and isinstance(y, Value), 'expected tensor arithmetic', node)
    size = x.size + y.size + 1
    require(size <= 128, 'expanded expression too large', node)
    return Value(op, x, y, size, x.tensor or y.tensor)


@dataclass(frozen=True)
class Index:
    """Nonnegative coefficients of p*BLOCK, lane, BLOCK, 1 and p respectively."""
    tile: int = 0
    lane: int = 0
    block: int = 0
    bias: int = 0
    pid: int = 0

    def at(self, p, l, b):
        return self.tile*p*b + self.lane*l + self.block*b + self.bias + self.pid*p


PID = Index(pid=1)
LANE = Index(lane=1)
BLOCK = Index(block=1)
BASE = Index(tile=1)
FLAT = Index(tile=1, lane=1)


@dataclass(frozen=True)
class Guard:
    """A strict comparison of an element address against the logical length."""
    address: Index


@dataclass(frozen=True)
class Read:
    buffer: int
    address: Index
    guard: Guard | None


@dataclass(frozen=True)
class Write:
    buffer: int
    address: Index
    guard: Guard | None
    value: Value


@dataclass
class Program:
    inputs: int
    effects: list[Read | Write] = field(default_factory=list)

    def index(self, op, x, y):
        if op == '*' and (x, y) in ((PID, BLOCK), (BLOCK, PID)):
            return BASE
        if op == '+' and (x, y) in ((BASE, LANE), (LANE, BASE)):
            return FLAT
        raise Unsupported('expected a block base plus lane index')

    def load(self, buffer, address, guard):
        result = Value('load', len(self.effects))
        self.effects.append(Read(buffer, address, guard))
        return result

    def store(self, buffer, address, guard, value):
        self.effects.append(Write(buffer, address, guard, value))


@dataclass(frozen=True)
class Summary:
    block: int
    reads: tuple[Read, ...]
    outputs: tuple[Write, ...]


def resolve(expr, reads, address):
    """Instantiate a store on its active path, substituting only live same-index loads."""
    require(isinstance(expr, Value), 'expected a scalar value')
    if expr.op == 'int':
        return expr
    if expr.op == 'load':
        require(expr.left in reads, 'use of a missing or later load')
        read = reads[expr.left]
        require(read.address == address, 'store depends on a different element or inactive lane')
        return Value('input', read.buffer)
    require(expr.op in EVAL, 'unsupported scalar operation')
    return binary(expr.op, resolve(expr.left, reads, address), resolve(expr.right, reads, address), None)


def execute(program, block):
    """Interpret all effects, not just the backward slice of the returned expression."""
    reads, outputs = {}, []
    for ident, op in enumerate(program.effects):
        require(op.address == FLAT, 'expected a canonical flat address')
        require(op.guard == Guard(op.address), 'every access must be guarded by its own index < N')
        if isinstance(op, Read):
            require(0 <= op.buffer < program.inputs, 'loads require an input buffer')
            reads[ident] = op
        else:
            require(isinstance(op, Write) and op.buffer == program.inputs, 'store only to the output')
            value = resolve(op.value, reads, op.address)
            outputs.append(Write(op.buffer, op.address, op.guard, value))
    require(len(outputs) == 1, 'expected exactly one output per lane')
    return Summary(block, tuple(reads.values()), tuple(outputs))
