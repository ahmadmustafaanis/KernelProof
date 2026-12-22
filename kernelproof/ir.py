"""Internal numeric and effect IR. Only the source front ends construct programs."""
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
import operator
from pathlib import Path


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
        if self.op == 'neg':
            return -self.left.evaluate(xs)
        return EVAL[self.op](self.left.evaluate(xs), self.right.evaluate(xs))

    def lean(self, index):
        if self.op == 'input':
            return f'(xs {self.left} {index})'
        if self.op == 'int':
            return str(self.left)
        if self.op == 'neg':
            return f'(-{self.left.lean(index)})'
        require(self.op in EVAL, 'unresolved operation in proof expression')
        return f'({self.left.lean(index)} {self.op} {self.right.lean(index)})'


def negate(x, node):
    # Do not turn -x into 0-x: exact values agree but signed zeros differ.
    require(isinstance(x, Value) and x.size + 1 <= 128, 'expected bounded arithmetic', node)
    return Value('neg', x, size=x.size + 1, tensor=x.tensor)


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

    # Include dead computations so discarded address arithmetic cannot wrap.
    intermediates: list[Index] = field(default_factory=list)

    def index(self, op, x, y):
        def affine(v):
            if isinstance(v, Value) and v.op == 'int':
                return Index(bias=v.left)
            require(isinstance(v, Index), 'data-dependent indexing is not supported')
            return v

        x, y = affine(x), affine(y)
        if op == '+':
            result = Index(x.tile+y.tile, x.lane+y.lane, x.block+y.block, x.bias+y.bias, x.pid+y.pid)
        elif op == '*':
            # Products are linear for a fixed block size: p * BLOCK is a
            # distinguished term, not interchangeable with p * literal.
            if x.tile or x.lane or x.pid:
                x, y = y, x
            require(not (x.tile or x.lane or x.pid) and (not x.block or not (y.tile or y.lane or y.block)),
                    'nonlinear index product')
            result = Index(x.bias*y.tile + x.block*y.pid, x.bias*y.lane,
                           x.block*y.bias + x.bias*y.block, x.bias*y.bias, x.bias*y.pid)
        else:
            raise Unsupported('indices support only addition and nonnegative scaling')
        require(result.at(1, 1, 1) < 2**31, 'oversized affine coefficient')
        self.intermediates.append(result)
        return result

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
    stride: int

    @property
    def limit(self):
        return length_bound(self.block, len(self.outputs))


def length_bound(block, count):
    return 2147482624 if count == 1 else 2**31 - block*count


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
    if expr.op == 'neg':
        return negate(resolve(expr.left, reads, address), None)
    require(expr.op in EVAL, 'unsupported scalar operation')
    return binary(expr.op, resolve(expr.left, reads, address), resolve(expr.right, reads, address), None)


def execute(program, block, count=1):
    """Interpret all effects, including unused reads, and infer the lane layout."""
    require(type(count) is int and 1 <= count <= 4, 'items_per_lane must be 1..4')
    reads, outputs = {}, []
    last_pid = (length_bound(block, count)-1) // (block*count)
    # All coefficients are nonnegative, so evaluating at the upper corner
    # proves a conservative bound on every intermediate in the admitted grid.
    for index in program.intermediates:
        require(index.at(last_pid, block-1, block) < 2**31, 'index intermediate may overflow')

    def normalize(address):
        require(isinstance(address, Index) and address.tile == count and not address.pid,
                f'expected a program stride of {count} * BLOCK')
        return Index(count, address.lane, bias=address.at(0, 0, block))

    for ident, op in enumerate(program.effects):
        address = normalize(op.address)
        require(isinstance(op.guard, Guard) and normalize(op.guard.address) == address,
                'every access must be guarded by its own index < N')
        guard = Guard(address)
        if isinstance(op, Read):
            require(0 <= op.buffer < program.inputs, 'loads require an input buffer')
            reads[ident] = Read(op.buffer, address, guard)
        else:
            require(isinstance(op, Write) and op.buffer == program.inputs, 'store only to the output')
            value = resolve(op.value, reads, address)
            outputs.append(Write(op.buffer, address, guard, value))
    require(len(outputs) == count, f'expected {count} independently guarded output(s) per lane')
    outputs.sort(key=lambda out: out.address.bias)
    stride = outputs[0].address.lane
    require(1 <= stride <= count and count % stride == 0, 'unsupported lane stride')
    # Within each group of stride*block cells the slots cover the residues
    # modulo stride. Lean independently checks coverage for the emitted addresses.
    expected = [Index(count, stride, bias=(j//stride)*stride*block + j%stride) for j in range(count)]
    require([o.address for o in outputs] == expected, 'overlapping or missing output addresses')
    require(all(r.address in expected for r in reads.values()), 'read outside the proved tile layout')
    return Summary(block, tuple(reads.values()), tuple(outputs), stride)


def unrolled_certificate(ref, summary):
    """Emit actual affine address and value clauses, ordered by store offset."""
    def select(branches):
        return ''.join(f'if j = {j} then {v} else\n  ' for j, v in enumerate(branches[:-1])) + branches[-1]

    b, s, outputs = summary.block, summary.stride, summary.outputs
    n = len(outputs)
    addresses = [f'p * {out.address.tile*b} + l * {out.address.lane} + {out.address.bias}' for out in outputs]
    values = [out.value.lean('(addr p l j)') for out in outputs]
    source = Path(__file__).with_name('unrolled.lean.in').read_text(encoding='utf8')
    args = dict(B=b, S=s, GROUP=b*s, K=n, TILE=n*b, LAST=n*b-1, LIMIT=summary.limit,
                ADDR=select(addresses), SPEC=ref.lean('i'), STORE=select(values))
    for key, value in args.items():
        source = source.replace('@' + key + '@', str(value))
    return source


class Schedule(Enum):
    LOGICAL = 'logical-row'
    TILE = 'reverse-tile'
    TREE = 'halving-tree'
    SERIAL_N = 'lane-zero-logical-prefix'
    SERIAL_BLOCK = 'lane-zero-whole-tile'


@dataclass(frozen=True)
class Reduction:
    square: bool
    divisor: str | int | None
    keepdim: bool = False


@dataclass(frozen=True)
class Row:
    reduction: Reduction
    epsilon: Fraction | None = None
    weighted: bool = False
    divide: bool = False
    masked: bool = True
    schedule: Schedule = Schedule.LOGICAL

    @property
    def rms(self):
        return self.epsilon is not None

    def result_squared(self, n, block):
        # Exact positive-input witness: all x=2 and w=3. No approximate sqrt.
        r = self.reduction
        divisor = {'N': n, 'BLOCK': block, None: 1}.get(r.divisor, r.divisor)
        v = Fraction(n * (4 if r.square else 2), divisor)
        if self.rms:
            return Fraction(36 if self.weighted else 4) / (v + self.epsilon)
        return v*v


@dataclass(frozen=True)
class Fill:
    slot: str
    element: Value


@dataclass(frozen=True)
class Barrier:
    """An unconditional, block-wide publication of preceding scratch writes."""


@dataclass(frozen=True)
class Halve:
    start: str | int
    condition: str
    divisor: int
    owner: str
    destination: str
    reads: tuple[str, str]
    end_of_stage: Barrier


@dataclass(frozen=True)
class Fold:
    owner: str
    start: int
    upper: str | int
    step: int
    initial: Fraction
    read: str
    publish: int


@dataclass(frozen=True)
class Consume:
    slot: int


def execute_scratch(effects, block):
    """Symbolically track which aggregate is visible in shared slot zero.

    Only a barrier makes a pending value available to all threads. The two
    induction rules match *local* loop effects, independent of the final row
    formula. Lean discharges the corresponding schedule obligation.
    """
    pending = visible = result = None
    x = Value('input', 0)
    for effect in effects:
        require(result is None, 'effect after reduction consumption')
        if isinstance(effect, Fill):
            require(visible is pending is None and effect.slot == 't', 'initialize scratch[threadIdx.x]')
            require(effect.element in (x, binary('*', x, x, None)), 'unsupported row summand')
            pending = Reduction(effect.element != x, None)
        elif isinstance(effect, Barrier):
            require(pending is not None, 'unexpected scratch barrier')
            visible, pending = pending, None
        elif isinstance(effect, (Fold, Halve)):
            require(isinstance(visible, Reduction) and pending is None,
                    'publish initialized scratch with __syncthreads() before reducing')
            if isinstance(effect, Halve):
                require(effect.start in ('half', block//2) and effect.condition == 'more' and effect.divisor == 2,
                        'halve stride from blockDim.x/2 while stride > 0')
                require(effect.owner == 'active' and effect.destination == 't' and effect.reads == ('t', 'partner'),
                        'each t < stride must add scratch[t+stride] to its own slot')
                require(isinstance(effect.end_of_stage, Barrier), 'missing end-of-stage barrier')
                visible = (visible, Schedule.TREE)
            else:
                require(effect.owner == 'first' and effect.publish == 0, 'thread zero must publish scratch[0]')
                require(effect.initial == effect.start == 0 and effect.step == 1 and effect.read == 'j',
                        'fold scratch[j] once per iteration, starting at zero')
                require(effect.upper in ('n', 'block', block), 'fold up to n or the full block')
                schedule = Schedule.SERIAL_N if effect.upper == 'n' else Schedule.SERIAL_BLOCK
                pending, visible = (visible, schedule), None
        elif isinstance(effect, Consume):
            require(effect.slot == 0 and isinstance(visible, tuple) and pending is None,
                    'read scratch[0] only after publishing the reduction with __syncthreads()')
            result = visible
        else:
            raise Unsupported('unknown shared-memory effect')
    require(result is not None, 'incomplete scratch program')
    return result
