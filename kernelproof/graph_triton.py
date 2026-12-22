"""Lower one masked Triton tile per row, without importing or executing it."""
import ast as a
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from .frontend import OPS, RESERVED, call, function, named, zero
from .graph import Access, Expr, Graph, KEEP, MATRIX, binary, input_at, literal, reduce_sum, unary
from .ir import Unsupported, require


@dataclass(frozen=True)
class _Pointer:
    buffer: int
    offset: str | None = None


def _arguments(node, positional, *trailing):
    """Bind exactly these arguments. Only trailing arguments may be keywords."""
    args = node.args
    remaining = trailing[len(args) - positional:]
    kw = {k.arg: k.value for k in node.keywords}
    require(positional <= len(args) <= positional + len(trailing)
            and len(kw) == len(node.keywords) and set(kw) == set(remaining),
            'unexpected, missing or duplicate Triton argument', node)
    return (*args, *(kw[k] for k in remaining))


def _offset(x, y, node):
    # The only possible partial sums of row*N + col. In particular, do not
    # cancel arithmetic that could overflow before the final address is formed.
    if x is None and y in ('row', 'base', 'col', 'cell'):
        return y
    require((x, y) in (('base', 'col'), ('col', 'base')), 'expected row*N + col', node)
    return 'cell'


class _Tile:
    def __init__(self, src):
        self.src = src
        names, self.body = function(src, True)
        self.inputs = tuple(names[:-3])
        require(1 <= len(self.inputs) <= 8, 'expected 1–8 matrix inputs')
        self.env = {name: _Pointer(i) for i, name in enumerate(names[:-2])}
        self.env.update(N='N', BLOCK='BLOCK')
        self.reads = []

    def lower(self):
        for stmt in self.body[:-1]:
            require(isinstance(stmt, a.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], a.Name), 'expected a simple assignment', stmt)
            name = stmt.targets[0].id
            require(name not in RESERVED and name not in self.env, 'no reassignment or shadowing', stmt)
            self.env[name] = self.expr(stmt.value)

        last = self.body[-1]
        require(isinstance(last, a.Expr) and call(last.value, 'tl', 'store'),
                'end with a single tl.store', last)
        store = last.value
        out = len(self.inputs)
        if len(store.args) == 2 and not store.keywords:
            ptr, value = map(self.expr, store.args)
            require(ptr == _Pointer(out, 'row') and isinstance(value, Expr) and value.shape == KEEP,
                    'store a reduced scalar at Out + row', store)
            write = Access(out, 'row', 'owner')
        else:
            ptr, value, mask = map(self.expr, _arguments(store, 2, 'mask'))
            require(ptr == _Pointer(out, 'cell') and isinstance(value, Expr) and value.shape == MATRIX
                    and mask == 'live', 'store a vector at Out + row*N + col with mask=col < N', store)
            write = Access(out, 'cell', 'live')
        return Graph('triton', self.inputs, value, tuple(self.reads), write)

    def expr(self, node):
        if isinstance(node, a.Name) and node.id in self.env:
            return self.env[node.id]
        if isinstance(node, a.Constant) and type(node.value) in (int, float):
            v = node.value
            if type(v) is float:
                # The AST alone cannot distinguish 1.00000000000000001 from 1.
                require(v.is_integer() and v <= 32767 and Decimal(a.get_source_segment(self.src, node)) == v,
                        'use an exact small integer constant', node)
            return literal(int(v))
        if isinstance(node, a.UnaryOp) and isinstance(node.op, a.USub):
            return unary('neg', self.expr(node.operand))
        if isinstance(node, a.BinOp):
            return self.arithmetic(node, self.expr(node.left), self.expr(node.right))
        if isinstance(node, a.Compare) and len(node.ops) == 1:
            x, y = self.expr(node.left), self.expr(node.comparators[0])
            require((isinstance(node.ops[0], a.Lt) and x == 'col' and y == 'N')
                    or (isinstance(node.ops[0], a.Gt) and x == 'N' and y == 'col'),
                    'expected col < N', node)
            return 'live'
        if isinstance(node, a.Call) and isinstance(node.func, a.Attribute) and named(node.func.value, 'tl'):
            return self.triton_call(node)
        raise Unsupported(f'line {node.lineno}: unsupported Triton expression {type(node).__name__}')

    def arithmetic(self, node, x, y):
        if isinstance(node.op, a.Div) and y == 'N':
            return unary('divN', x)
        if isinstance(x, Expr) and isinstance(y, Expr) and type(node.op) in OPS:
            return binary(OPS[type(node.op)], x, y)
        if isinstance(node.op, a.Mult) and (x, y) in (('row', 'N'), ('N', 'row')):
            return 'base'
        if isinstance(node.op, a.Add):
            if isinstance(y, _Pointer):
                x, y = y, x
            if isinstance(x, _Pointer):
                return _Pointer(x.buffer, _offset(x.offset, y, node))
            return _offset(x, y, node)
        raise Unsupported(f'line {node.lineno}: invalid tile arithmetic or offset')

    def triton_call(self, node):
        op = node.func.attr
        if op == 'program_id':
            axis, = _arguments(node, 0, 'axis')
            require(zero(axis), 'expected tl.program_id(0)', node)
            return 'row'
        if op == 'arange':
            start, end = _arguments(node, 2)
            require(zero(start) and self.expr(end) == 'BLOCK', 'expected tl.arange(0, BLOCK)', node)
            return 'col'
        if op == 'load':
            ptr, mask, other = map(self.expr, _arguments(node, 1, 'mask', 'other'))
            require(isinstance(ptr, _Pointer) and ptr.buffer < len(self.inputs) and ptr.offset == 'cell'
                    and mask == 'live' and other == literal(0),
                    'load an input at row*N + col with mask=col < N and other=0', node)
            # Record the effect here, even if the value will never reach the store.
            self.reads.append(Access(ptr.buffer, 'cell', 'live'))
            return input_at(ptr.buffer)
        if op == 'sum':
            vector, axis = _arguments(node, 1, 'axis')
            require(zero(axis), 'use tl.sum(vector, axis=0)', node)
            return reduce_sum(self.expr(vector), keepdim=True)
        if op == 'where':
            mask, vector, other = map(self.expr, _arguments(node, 3))
            require(mask == 'live' and other == literal(0), 'expected tl.where(col < N, vector, 0)', node)
            return unary('mask', vector)
        if op == 'abs':
            value, = _arguments(node, 1)
            return unary('abs', self.expr(value))
        if op == 'maximum':
            x, y = map(self.expr, _arguments(node, 2))
            if x == literal(0):
                x, y = y, x
            require(y == literal(0), 'expected tl.maximum(value, 0)', node)
            return unary('relu', x)
        raise Unsupported(f'line {node.lineno}: unsupported Triton call')


def parse(src: str) -> Graph:
    try:
        return _Tile(src).lower()
    except (SyntaxError, RecursionError, InvalidOperation) as exc:
        raise Unsupported('malformed or excessively nested Triton source') from exc
