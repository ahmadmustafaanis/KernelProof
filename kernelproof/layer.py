"""Last-axis affine LayerNorm: closed lowering to a masked two-pass tile."""
import ast as a
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from .frontend import RESERVED, Unsupported, call, function, named, require, zero


def _function(src, kernel):
    try:
        return function(src, kernel, length='D')
    except (SyntaxError, RecursionError) as exc:
        raise Unsupported('invalid LayerNorm source') from exc


def _args(op, *params):
    """Bind a complete fixed signature, without expansions or duplicate keys."""
    args = dict(zip(params, op.args))
    require(len(args) == len(op.args), 'too many arguments', op)
    for kw in op.keywords:
        require(kw.arg in params and kw.arg not in args, 'unexpected or duplicate keyword', op)
        args[kw.arg] = kw.value
    require(len(args) == len(params), 'missing arguments', op)
    return [args[p] for p in params]


def _number(src, t):
    require(isinstance(t, a.Constant) and type(t.value) in (float, int), 'expected decimal', t)
    try:
        d = Decimal(a.get_source_segment(src, t))
    except InvalidOperation as exc:
        raise Unsupported('invalid decimal') from exc
    require(d.is_finite() and -16 <= d.as_tuple().exponent <= 8 and len(d.as_tuple().digits) <= 16,
            'decimal outside supported range', t)
    return d


@dataclass(frozen=True)
class Layer:
    epsilon: Decimal


def parse_reference(src: str) -> Layer:
    names, body = _function(src, False)
    require(len(names) == 3 and len(body) == 1 and isinstance(body[0], a.Return),
            'expected LayerNorm return with input, weight, bias')
    op = body[0].value
    require(isinstance(op, a.Call) and isinstance(op.func, a.Attribute)
            and op.func.attr == 'layer_norm' and isinstance(op.func.value, a.Attribute)
            and op.func.value.attr == 'functional' and isinstance(op.func.value.value, a.Attribute)
            and op.func.value.value.attr == 'nn' and named(op.func.value.value.value, 'torch'),
            'expected torch.nn.functional.layer_norm')
    x, shape, w, b, eps = _args(op, 'input', 'normalized_shape', 'weight', 'bias', 'eps')
    require(all(named(t, name) for t, name in zip((x, w, b), names)), 'incorrect LayerNorm inputs')
    require(isinstance(shape, (a.List, a.Tuple)) and len(shape.elts) == 1, 'normalize one axis')
    dim = shape.elts[0]
    require(isinstance(dim, a.Subscript) and isinstance(dim.value, a.Attribute)
            and named(dim.value.value, names[0]) and dim.value.attr == 'shape'
            and isinstance(dim.slice, a.UnaryOp) and isinstance(dim.slice.op, a.USub)
            and isinstance(dim.slice.operand, a.Constant) and type(dim.slice.operand.value) is int
            and dim.slice.operand.value == 1, 'normalize x.shape[-1]', dim)
    epsilon = _number(src, eps)
    require(epsilon > 0, 'expected positive epsilon', eps)
    return Layer(epsilon)


# A transition is defined only when operand roles establish the operation's
# shape, addressing and data dependencies. Temporaries may alias any role.
_ADD = {
    ('base', 'col'): 'offset', ('col', 'base'): 'offset',
    ('X', 'offset'): 'input', ('X', 'base'): 'xbase', ('xbase', 'col'): 'input',
    ('Out', 'offset'): 'output', ('Out', 'base'): 'obase', ('obase', 'col'): 'output',
    ('W', 'col'): 'weight', ('B', 'col'): 'bias', ('var', 'eps'): 'shift',
}
_MUL = {('row', 'D'): 'base', ('D', 'row'): 'base', ('center', 'center'): 'square'}
_DIV = {('sum', 'D'): 'mean', ('sumSquare', 'D'): 'var'}
_FACTORS = {'center': '(centered x n p j)', 'inv': '(1 / root (secondPass x n p + @EPS@))',
            'w': '(paramLoad w n j)'}


@dataclass(frozen=True)
class Product:
    factors: frozenset[str]
    lean: str


def _product(v):
    if v in _FACTORS:
        return Product(frozenset([v]), _FACTORS[v])
    return v if isinstance(v, Product) else None


class _Tile:
    def __init__(self, src, epsilon):
        self.src = src
        self.epsilon = epsilon
        names, self.body = _function(src, True)
        require(len(names) == 6, 'expected input, weight, bias, output, D, BLOCK')
        self.env = dict(zip(names, ('X', 'W', 'B', 'Out', 'D', 'BLOCK')))

    def lower(self):
        for stmt in self.body[:-1]:
            require(isinstance(stmt, a.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], a.Name), 'only simple assignments', stmt)
            name = stmt.targets[0].id
            require(name not in RESERVED and name not in self.env, 'no rebinding', stmt)
            self.env[name] = self.expr(stmt.value)
        last = self.body[-1]
        require(isinstance(last, a.Expr) and call(last.value, 'tl', 'store'), 'end with tl.store', last)
        dest, value, mask = _args(last.value, 'pointer', 'value', 'mask')
        require(self.expr(dest) == 'output' and self.expr(mask) == 'mask', 'wrong store address or mask', last)
        result = self.expr(value)
        require(isinstance(result, tuple) and result[0] == 'affine', 'expected affine LayerNorm', last)
        return result[1]

    def expr(self, t):
        if isinstance(t, a.Name) and t.id in self.env:
            return self.env[t.id]
        if isinstance(t, a.Constant):
            d = _number(self.src, t)
            if d == 0:
                return 'zero'
            if d == self.epsilon:
                return 'eps'
        if isinstance(t, a.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], a.Lt):
            if self.expr(t.left) == 'col' and self.expr(t.comparators[0]) == 'D':
                return 'mask'
        if isinstance(t, a.BinOp):
            x, y = self.expr(t.left), self.expr(t.right)
            rules = {a.Add: _ADD, a.Mult: _MUL, a.Div: _DIV, a.Sub: {('x', 'mean'): 'delta'}}
            role = rules.get(type(t.op), {}).get((x, y))
            if role:
                return role
            if isinstance(t.op, a.Mult):
                left, right = _product(x), _product(y)
                if left and right and left.factors.isdisjoint(right.factors):
                    return Product(left.factors | right.factors, f'({left.lean} * {right.lean})')
            if isinstance(t.op, a.Add) and isinstance(x, Product) and x.factors == _FACTORS.keys() and y == 'b':
                return ('affine', f'{x.lean} + paramLoad b n j')
        if call(t, 'tl', 'program_id') and zero(_args(t, 'axis')[0]):
            return 'row'
        if call(t, 'tl', 'arange'):
            lo, hi = _args(t, 'start', 'end')
            if zero(lo) and self.expr(hi) == 'BLOCK':
                return 'col'
        if call(t, 'tl', 'load'):
            ptr, mask, other = _args(t, 'pointer', 'mask', 'other')
            require(self.expr(mask) == 'mask' and self.expr(other) == 'zero', 'use masked zero loads', t)
            role = {'input': 'x', 'weight': 'w', 'bias': 'b'}.get(self.expr(ptr))
            if role:
                return role
        if call(t, 'tl', 'sum'):
            value, axis = _args(t, 'input', 'axis')
            require(zero(axis), 'reduce axis 0', t)
            role = {'x': 'sum', 'square': 'sumSquare'}.get(self.expr(value))
            if role:
                return role
        if call(t, 'tl', 'where'):
            if list(map(self.expr, _args(t, 'condition', 'x', 'y'))) == ['mask', 'delta', 'zero']:
                return 'center'
        if call(t, 'tl', 'rsqrt') and len(t.args) == 1 and not t.keywords and self.expr(t.args[0]) == 'shift':
            return 'inv'
        raise Unsupported(f'line {t.lineno}: unsupported LayerNorm expression or address')


def certificate(parsed: Layer, kernel_code: str, block: int) -> str:
    require(type(block) is int and block in (32, 64, 128, 256, 512, 1024), 'invalid block')
    output = _Tile(kernel_code, parsed.epsilon).lower()
    eps = Fraction(parsed.epsilon)
    source = Path(__file__).with_name('rows.lean.in').read_text(encoding='utf8')
    layer = Path(__file__).with_name('layer.lean.in').read_text(encoding='utf8')
    params = dict(CORRECT=layer, OUTPUT=output, EPS=f'({eps.numerator} / {eps.denominator})',
                  B=str(block), WIDTH='', ACTIVE='j < n', ELEMENT='v', REDUCE='rfl')
    for key, value in params.items():
        source = source.replace('@' + key + '@', value)
    return source


def contract(parsed: Layer, block: int) -> str:
    return (f'Exact real LayerNorm, population variance, eps={parsed.epsilon}, rsqrt=1/sqrt, not IEEE. '
            f'Disjoint contiguous X[M,D], W[D], B[D], Out[M,D], D, BLOCK={block} in that order; '
            'grid=(M,), M >= 1, 1 <= D <= BLOCK, M*D + BLOCK <= 2^31.')


def prompt(parsed: Layer, block: int) -> str:
    return ('Return raw Python only: one @triton.jit function with signature '
            '(X, W, B, Out, D, BLOCK: tl.constexpr). ' + contract(parsed, block) +
            ' Use fresh simple assignments. col=tl.arange(0, BLOCK), i=tl.program_id(0)*D+col, '
            'mask=col<D. Use tl.load(ptr, mask, 0.) for X+i, W+col, B+col giving x,w,b. '
            'mean=tl.sum(x,0)/D; c=tl.where(mask,x-mean,0.); v=tl.sum(c*c,0)/D. '
            f'End with tl.store(Out+i,c*tl.rsqrt(v+{parsed.epsilon})*w+b,mask).')
