"""Internal numeric and effect IR. Only the source front ends construct programs."""
from dataclasses import dataclass, field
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
