"""Closed row-wise grammar and certificate builder for the single-tile backend."""
import ast as a
from fractions import Fraction
from pathlib import Path

from .ir import Reduction, Row, Schedule
from .frontend import function, require, Unsupported, RESERVED, call, zero


def reduction_reference(src):
    _, body = function(src, False)
    return any(isinstance(t, a.Call) and isinstance(t.func, a.Attribute)
               and t.func.attr in ('sum', 'mean') for stmt in body for t in a.walk(stmt))


def keywords(node):
    kw = {k.arg: k.value for k in node.keywords}
    require(None not in kw and len(kw) == len(node.keywords), 'unexpected keyword expansion or duplicate', node)
    return kw


class RowParser:
    def __init__(self, src, kernel, full=False):
        self.src = src
        self.kernel = kernel
        self.full = full
        names, self.body = function(src, kernel)
        self.names = names
        self.inputs = names[:-3] if kernel else names
        require(len(self.inputs) in (1, 2), 'expected x and optional RMSNorm weight')
        self.env = dict(zip(self.inputs, ('X', 'W') if kernel else ('x', 'w')))
        if kernel:
            self.env.update({names[-3]: 'Out', 'N': 'N', 'BLOCK': 'BLOCK'})
        self.masked = None
        self.schedule = Schedule.TILE if kernel else Schedule.LOGICAL

    def parse(self):
        for stmt in self.body[:-1]:
            require(isinstance(stmt, a.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], a.Name),
                    'only simple assignments in row programs', stmt)
            key = stmt.targets[0].id
            require(key not in self.env and key not in RESERVED, 'no rebinding', stmt)
            self.env[key] = self.expr(stmt.value)
        last = self.body[-1]
        if self.kernel:
            require(isinstance(last, a.Expr) and call(last.value, 'tl', 'store') and len(last.value.args) == 2,
                    'end with a single tl.store', last)
            op = last.value
            dest = self.expr(op.args[0])
            value = self.expr(op.args[1])
            if isinstance(value, Reduction):
                require(dest == 'outRow' and not op.keywords, 'sum/mean must store to Out + row', last)
            else:
                require(dest == 'outCell', 'RMSNorm must store to Out + row*N + col', last)
                self.mask(op, False)
        else:
            require(isinstance(last, a.Return), 'expected return', last)
            value = self.expr(last.value)
        if isinstance(value, Reduction):
            require(len(self.inputs) == 1 and not value.keepdim, 'return [M] with no keepdim for scalar reductions')
            return Row(value, masked=self.masked is not False, schedule=self.schedule)
        # Multiplication order is immaterial under the stated exact field semantics.
        factors = list(value[1]) if isinstance(value, tuple) and value[0] == 'product' else []
        require(factors.count('x') == 1 and factors.count('w') <= 1, 'expected x * rsqrt(mean(x*x)+eps) [* w]')
        factors.remove('x')
        weighted = 'w' in factors
        if weighted:
            factors.remove('w')
        require(len(factors) == 1 and isinstance(factors[0], tuple) and factors[0][0] in ('inv', 'div'),
                'expected one reciprocal square root factor')
        kind, red, eps = factors[0]
        require(self.kernel or (red.keepdim and red.square and red.divisor == 'N'
                                and weighted == (len(self.inputs) == 2)),
                'RMSNorm needs mean(x*x, dim=-1, keepdim=True) and optional weight')
        return Row(red, eps, weighted, kind == 'div', self.masked is not False, self.schedule)

    def mask(self, node, load):
        kw = keywords(node)
        if kw:
            require(set(kw) == ({'mask', 'other'} if load else {'mask'})
                    and self.expr(kw['mask']) == 'mask' and (not load or zero(kw['other'])),
                    'use mask=col < N and load other=0', node)
        else:
            require(self.full, 'unmasked row access requires explicit width=block', node)
        require(self.masked in (None, bool(kw)), 'use consistent masking for all row accesses', node)
        self.masked = bool(kw)

    def reference_reduce(self, node):
        op = node.func.attr
        args = node.args
        if call(node, 'torch', op):
            require(args, 'expected reduction input', node)
            arg, args = args[0], args[1:]
        else:
            arg = node.func.value
        kw = keywords(node)
        require(set(kw) <= {'dim', 'keepdim'} and len(args) + ('dim' in kw) == 1,
                'specify dim=-1 or dim=1', node)
        axis = args[0] if args else kw['dim']
        require(a.unparse(axis) in ('-1', '1'), 'only the last axis of [M,N] is supported', node)
        keep = kw.get('keepdim')
        require(keep is None or (isinstance(keep, a.Constant) and type(keep.value) is bool),
                'keepdim must be boolean', node)
        val = self.expr(arg)
        require(val in ('x', 'square'), 'reduce x or x*x', node)
        return Reduction(val == 'square', 'N' if op == 'mean' else None, bool(keep and keep.value))

    def expr(self, t):
        if isinstance(t, a.Name) and t.id in self.env:
            return self.env[t.id]
        if isinstance(t, a.Constant) and type(t.value) in (float, int):
            require(1e-12 <= t.value <= 32767, 'positive constant outside supported range', t)
            v = Fraction(str(t.value))
            require(v == Fraction(a.get_source_segment(self.src, t)) and v.denominator <= 10**12,
                    'use a simple decimal literal', t)
            return v
        if isinstance(t, a.BinOp):
            return self.binary(t, self.expr(t.left), self.expr(t.right))
        if not self.kernel:
            if isinstance(t, a.Call) and isinstance(t.func, a.Attribute) and t.func.attr in ('mean', 'sum'):
                return self.reference_reduce(t)
            if call(t, 'torch', 'square') and len(t.args) == 1 and not t.keywords and self.expr(t.args[0]) == 'x':
                return 'square'
        else:
            if call(t, 'tl', 'program_id') and a.unparse(t) in ('tl.program_id(0)', 'tl.program_id(axis=0)'):
                return 'row'
            if call(t, 'tl', 'arange') and a.unparse(t) == 'tl.arange(0, BLOCK)':
                return 'col'
            if isinstance(t, a.Compare):
                require(len(t.ops) == 1 and isinstance(t.ops[0], a.Lt) and self.expr(t.left) == 'col'
                        and self.expr(t.comparators[0]) == 'N', 'require col < N', t)
                return 'mask'
            if call(t, 'tl', 'load') and len(t.args) == 1:
                ptr = self.expr(t.args[0])
                require(ptr in ('xCell', 'weight'), 'load X + row*N + col or W + col only', t)
                self.mask(t, True)
                return 'x' if ptr == 'xCell' else 'w'
            if call(t, 'tl', 'sum'):
                kw = keywords(t)
                require(len(t.args) == 1 and set(kw) == {'axis'} and zero(kw['axis']),
                        'use tl.sum(vector, axis=0)', t)
                v = self.expr(t.args[0])
                require(v in ('x', 'square'), 'sum loaded x or x*x', t)
                return Reduction(v == 'square', None)
        mod = 'tl' if self.kernel else 'torch'
        for op in ('sqrt', 'rsqrt'):
            if call(t, mod, op) and len(t.args) == 1 and not t.keywords:
                v = self.expr(t.args[0])
                require(isinstance(v, tuple) and v[0] == 'shift', 'add positive epsilon before sqrt', t)
                return ('inv' if op == 'rsqrt' else 'root', *v[1:])
        raise Unsupported(f"line {getattr(t, 'lineno', '?')}: unsupported row expression {type(t).__name__}")

    def binary(self, t, x, y):
        if isinstance(t.op, a.Add):
            if isinstance(x, Reduction) and isinstance(y, Fraction):
                return ('shift', x, y)
            if self.kernel:
                addr = {('base', 'col'): 'offset', ('X', 'offset'): 'xCell', ('X', 'base'): 'xBase',
                        ('xBase', 'col'): 'xCell', ('W', 'col'): 'weight', ('Out', 'row'): 'outRow',
                        ('Out', 'offset'): 'outCell', ('Out', 'base'): 'outBase', ('outBase', 'col'): 'outCell'}
                if (x, y) in addr:
                    return addr[x, y]
        if isinstance(t.op, a.Div):
            if self.kernel and isinstance(x, Reduction) and x.divisor is None:
                if isinstance(y, Fraction) and y.denominator == 1:
                    y = int(y)
                require(y in ('N', 'BLOCK') or type(y) is int, 'divide by N', t)
                return Reduction(x.square, y)
            if isinstance(y, tuple) and y[0] == 'root' and x in ('x', Fraction(1)):
                inv = ('div', *y[1:])
                return ('product', ('x', inv)) if x == 'x' else inv
        if isinstance(t.op, a.Mult):
            if self.kernel and (x, y) in [('row', 'N'), ('N', 'row')]:
                return 'base'
            if x == y == 'x':
                return 'square'
            def factors(v):
                return v[1] if isinstance(v, tuple) and v[0] == 'product' else (v,)
            product = factors(x) + factors(y)
            require(len(product) <= 3 and all(v in ('x', 'w') or
                    (isinstance(v, tuple) and v[0] in ('inv', 'div')) for v in product),
                    'expected x, optional weight, and reciprocal sqrt', t)
            return ('product', product)
        raise Unsupported(f'line {t.lineno}: invalid row arithmetic or address')


def witness(ref, kernel, names, block, width):
    for n in ([width] if width else [3, 2, block]):
        a2, b2 = (row.result_squared(n, block) for row in (ref, kernel))
        if a2 != b2:
            return dict(M=1, N=n, index=[0, 0] if ref.rms else [0],
                        constant_inputs=dict(zip(names, (2, 3))),
                        expected_squared=str(a2), actual_squared=str(b2))
    return None


def formula(row, ref, block):
    red = row.reduction
    value = '(refReduce x n p)' if ref else '(kernelReduce x n p)'
    if red.divisor is not None:
        den = {'N': 'n', 'BLOCK': str(block)}.get(red.divisor, str(red.divisor))
        value = f'({value} / count {den})'
    if not row.rms:
        return value
    eps = row.epsilon
    root = f'(root ({value} + ({eps.numerator} / {eps.denominator})))'
    x = '(x (p*n+j))' if ref else '(load x n p j)'
    output = f'({x} / {root})' if row.divide else f'({x} * (1 / {root}))'
    return output + (' * w j' if row.weighted else '')


def template(name):
    return Path(__file__).with_name(name + '.lean.in').read_text(encoding='utf8')


def row_template(correct, schedule=Schedule.TILE, block=None, scalar=False):
    if schedule is Schedule.TILE:
        parts = dict(FOLD=template('triton_fold'), SHARED='', CHECK='', WRITER='',
                     ROW_NAME='correct', SPAN='@B@', LE='shape.2')
    else:
        from .cuda_tree import parts as cuda_parts
        parts = cuda_parts(schedule, block, scalar)
    source = template('rows').replace('@CORRECT@', correct)
    for key, value in parts.items():
        source = source.replace('@' + key + '@', value)
    return source


def geometry(kernel, block, width):
    active = 'n' if kernel.masked else str(block)
    return dict(B=str(block), WIDTH=f'(_width : n = {width})' if width else '',
                ACTIVE=f'j < {active}', STORE=f'k < {active}', OTHER=f'v < {active}')


def layout(kernel, block, width):
    source = row_template('', kernel.schedule, block)
    prefix, marker, _ = source.partition('def element ')
    require(marker and (kernel.masked or width == block), 'invalid row layout')
    source = prefix + template('row_layout')
    for key, value in geometry(kernel, block, width).items():
        source = source.replace('@' + key + '@', value)
    return source


def certificate(ref, kernel, block, width):
    require(type(block) is int and block in (32, 64, 128, 256, 512, 1024), 'invalid block size')
    require(width is None or (type(width) is int and 1 <= width <= block), 'width must be in 1..block')
    require(kernel.masked or width == block, 'unmasked loads require width == block')
    # Never collapse differing summands to a shared definition on a probe match.
    require(ref.reduction.square == kernel.reduction.square, 'different reduction summands')
    require(ref.rms == kernel.rms and ref.weighted == kernel.weighted and ref.epsilon == kernel.epsilon,
            'normalization mismatch')
    divisor = kernel.reduction.divisor
    other_den = divisor != ref.reduction.divisor
    if other_den:
        require(width is not None and ref.reduction.divisor == 'N' and
                (width == divisor or (divisor == 'BLOCK' and width == block)),
                'denominator must match the logical width')
    source = row_template(template('rms' if ref.rms else 'reduce'), kernel.schedule, block, not ref.rms)
    params = dict(**geometry(kernel, block, width), WEIGHT='w' if ref.weighted else '',
                  ARG='_width' if width else '', ELEMENT='v * v' if ref.reduction.square else 'v',
                  REDUCE=('' if kernel.masked else 'rw [_width]\n  ') + 'split <;> grind',
                  REF=formula(ref, True, block), KERNEL=formula(kernel, False, block),
                  DENOM='rw [_width]' if other_den else '')
    for key, value in params.items():
        source = source.replace('@' + key + '@', value)
    return "\n".join(line.rstrip() for line in source.splitlines()) + "\n"
