"""Trusted lowering of a closed tiled-matmul fragment to matmul.lean.in."""
import ast as a
from pathlib import Path

from .frontend import RESERVED, Unsupported, call, function, named, reject_underflow, require, zero


def parse_reference(src: str):
    try:
        names, body = function(src, False)
    except (SyntaxError, RecursionError) as exc:
        raise Unsupported('invalid matrix reference') from exc
    require(len(names) == 2 and len(body) == 1 and isinstance(body[0], a.Return),
            'expected a two-matrix product')
    expr = body[0].value
    if isinstance(expr, a.BinOp) and isinstance(expr.op, a.MatMult):
        operands = [expr.left, expr.right]
    else:
        require((call(expr, 'torch', 'matmul') or call(expr, 'torch', 'mm'))
                and len(expr.args) == 2 and not expr.keywords, 'expected torch.matmul(a, b)')
        operands = expr.args
    require(all(named(x, name) for x, name in zip(operands, names)),
            'multiply the two parameters in order')
    return tuple(names)


def contract(parsed, block: int) -> str:
    require(type(block) is int and block in (32, 64, 128, 256, 512, 1024), 'invalid matmul block')
    return ('Exact arithmetic, no IEEE rounding; positive M,N,K, disjoint contiguous row-major '
            'float32 A[M,K], B[K,N], fresh Out[M,N]. Arguments A,B,Out,M,N,K,BM,BN,BK; '
            f'BM={block}, BN=BK=32; grid=(ceil(M/BM),ceil(N/BN)). '
            '(M+BM)*(K+BK), (K+BK)*(N+BN), (M+BM)*(N+BN) each <= 2^31.')


def prompt(parsed, block: int) -> str:
    return ('Return just ASCII Python source, one @triton.jit function, no imports or launcher. '
            + contract(parsed, block) + ' Annotate only BM,BN,BK as tl.constexpr. Use '
            'r=tl.program_id(0)*BM+tl.arange(0,BM), c similarly on axis 1 with BN. '
            'acc=tl.zeros((BM,BN),tl.float32). In for start in range(0,K,BK): use '
            'k=start+tl.arange(0,BK), a=tl.load(A+r[:,None]*K+k[None,:],'
            '(r[:,None]<M)&(k[None,:]<K),0.), analogous b for B with k,c and stride N, '
            'then acc+=tl.dot(a,b,input_precision="ieee"). End with '
            'tl.store(Out+r[:,None]*N+c[None,:],acc,(r[:,None]<M)&(c[None,:]<N)).')


# Abstract values encode expression semantics, not source identifiers. Only
# these constructors exist; in particular rows and columns are not interchangeable.
_RULES = {}


def _rule(op, x, y, result, *, symmetric=False):
    _RULES[op, x, y] = result
    if symmetric:
        _RULES[op, y, x] = result


for _axis, _tile, _idx in [('pid0', 'BM', 'r'), ('pid1', 'BN', 'c')]:
    _rule(a.Mult, _axis, _tile, 'base'+_idx, symmetric=True)
    _rule(a.Add, 'base'+_idx, 'lane'+_tile, _idx, symmetric=True)
_rule(a.Add, 'start', 'laneBK', 'k', symmetric=True)
for _ptr, _row, _col, _height, _stride in [('A', 'r', 'k', 'M', 'K'),
                                          ('B', 'k', 'c', 'K', 'N'),
                                          ('Out', 'r', 'c', 'M', 'N')]:
    _rule(a.Lt, _row+'↓', _height, _row+'↓ok')
    _rule(a.Lt, _col+'→', _stride, _col+'→ok')
    _rule(a.BitAnd, _row+'↓ok', _col+'→ok', 'mask'+_ptr, symmetric=True)
    _rule(a.Mult, _row+'↓', _stride, 'stride'+_ptr, symmetric=True)
    _rule(a.Add, _ptr, 'stride'+_ptr, 'row'+_ptr)
    _rule(a.Add, 'row'+_ptr, _col+'→', 'ptr'+_ptr)
    _rule(a.Add, 'stride'+_ptr, _col+'→', 'offset'+_ptr, symmetric=True)
    _rule(a.Add, _ptr, 'offset'+_ptr, 'ptr'+_ptr)


def _args(node, positional, options):
    """Bind required trailing arguments supplied either positionally or by name."""
    extra = len(node.args) - positional
    require(0 <= extra <= len(options), 'wrong positional arguments', node)
    args = dict(zip(options, node.args[positional:]))
    for kw in node.keywords:
        require(kw.arg in options and kw.arg not in args, 'unexpected keyword', kw)
        args[kw.arg] = kw.value
    require(len(args) == len(options), 'missing required argument', node)
    return [*node.args[:positional], *(args[k] for k in options)]


def _expr(n, env):
    if isinstance(n, a.Name) and n.id in env:
        return env[n.id]
    if isinstance(n, a.BinOp):
        key = type(n.op), _expr(n.left, env), _expr(n.right, env)
        if key in _RULES:
            return _RULES[key]
    if isinstance(n, a.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], a.Lt):
        key = a.Lt, _expr(n.left, env), _expr(n.comparators[0], env)
        if key in _RULES:
            return _RULES[key]
    if isinstance(n, a.Subscript) and isinstance(n.slice, a.Tuple) and len(n.slice.elts) == 2:
        idx = _expr(n.value, env)
        for j, dim in enumerate(n.slice.elts):
            other = n.slice.elts[1-j]
            if (idx in ('r', 'k', 'c') and isinstance(dim, a.Slice)
                    and dim.lower is dim.upper is dim.step is None
                    and isinstance(other, a.Constant) and other.value is None):
                return idx + ('↓' if j == 0 else '→')
    if call(n, 'tl', 'program_id'):
        axis, = _args(n, 0, ['axis'])
        require(isinstance(axis, a.Constant) and type(axis.value) is int and axis.value in (0, 1),
                'grid axes are 0 and 1', axis)
        return 'pid' + str(axis.value)
    if call(n, 'tl', 'arange'):
        start, stop = _args(n, 2, [])
        tile = _expr(stop, env)
        require(zero(start) and tile in ('BM', 'BN', 'BK'), 'expected 0..tile', n)
        return 'lane' + tile
    if call(n, 'tl', 'load'):
        ptr, mask, pad = _args(n, 1, ['mask', 'other'])
        address = _expr(ptr, env)
        require(address in ('ptrA', 'ptrB') and _expr(mask, env) == 'mask'+address[-1]
                and isinstance(pad, a.Constant) and type(pad.value) in (int, float) and pad.value == 0,
                'expected zero-padded masked input tile', n)
        return 'load'+address[-1]
    if call(n, 'tl', 'dot'):
        require(len(n.args) == 2 and len(n.keywords) == 1 and n.keywords[0].arg == 'input_precision'
                and isinstance(n.keywords[0].value, a.Constant) and n.keywords[0].value.value == 'ieee'
                and [_expr(arg, env) for arg in n.args] == ['loadA', 'loadB'],
                'expected tl.dot of the masked tiles in order with input_precision="ieee"', n)
        return 'dot'
    raise Unsupported(f'line {getattr(n, "lineno", "?")}: unsupported matmul expression')


def _fresh(target, env):
    require(isinstance(target, a.Name) and target.id not in RESERVED | {'range'}
            and target.id not in env, 'expected a fresh local', target)
    return target.id


def _assignment(stmt, env):
    require(isinstance(stmt, a.Assign) and len(stmt.targets) == 1, 'expected assignment', stmt)
    return _fresh(stmt.targets[0], env), stmt.value


def _loop(stmt, outer, acc):
    it = stmt.iter
    require(not stmt.orelse and isinstance(it, a.Call) and named(it.func, 'range')
            and not it.keywords and len(it.args) == 3 and zero(it.args[0])
            and [_expr(arg, outer) for arg in it.args[1:]] == ['K', 'BK'],
            'expected range(0,K,BK)', stmt)
    env = outer.copy()
    env[_fresh(stmt.target, env)] = 'start'
    for s in stmt.body[:-1]:
        name, rhs = _assignment(s, env)
        env[name] = _expr(rhs, env)
    update = stmt.body[-1]
    if isinstance(update, a.AugAssign) and isinstance(update.op, a.Add) and named(update.target, acc):
        dot = update.value
    else:
        require(isinstance(update, a.Assign) and len(update.targets) == 1 and named(update.targets[0], acc)
                and isinstance(update.value, a.BinOp) and isinstance(update.value.op, a.Add)
                and named(update.value.left, acc), 'expected acc += dot', update)
        dot = update.value.right
    require(_expr(dot, env) == 'dot', 'accumulate one tile dot', dot)


def _attr(node, module, name):
    return isinstance(node, a.Attribute) and named(node.value, module) and node.attr == name


def _kernel(src):
    require(type(src) is str and src.isascii() and len(src) <= 12000, 'expected short ASCII source')
    tree = a.parse(src)
    require(sum(1 for _ in a.walk(tree)) <= 600 and len(tree.body) == 1
            and isinstance(tree.body[0], a.FunctionDef), 'provide one small Triton function')
    reject_underflow(src, tree)
    f = tree.body[0]
    args = f.args
    require(len(f.decorator_list) == 1 and _attr(f.decorator_list[0], 'triton', 'jit')
            and not (args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg or args.kwarg
                     or f.returns or getattr(f, 'type_params', None)) and len(args.args) == 9
            and not any(p.annotation for p in args.args[:6])
            and all(_attr(p.annotation, 'tl', 'constexpr') for p in args.args[6:]),
            'use @triton.jit with A,B,Out,M,N,K and three constexpr tiles')
    names = [p.arg for p in args.args]
    require(len(set(names)) == 9 and not (RESERVED | {'range'}).intersection(names + [f.name]),
            'reserved or duplicate name')
    env = dict(zip(names, ('A', 'B', 'Out', 'M', 'N', 'K', 'BM', 'BN', 'BK')))
    acc = None
    loop = False
    for s in f.body[:-1]:
        if isinstance(s, a.For):
            require(acc and not loop, 'expected one loop after accumulator init', s)
            _loop(s, env, acc)
            loop = True
            continue
        name, rhs = _assignment(s, env)
        if call(rhs, 'tl', 'zeros'):
            shape, dtype = _args(rhs, 1, ['dtype'])
            require(not acc and isinstance(shape, a.Tuple)
                    and [_expr(t, env) for t in shape.elts] == ['BM', 'BN']
                    and _attr(dtype, 'tl', 'float32'), 'expected one BM x BN zero accumulator', s)
            acc = name
            env[name] = 'acc'
        else:
            env[name] = _expr(rhs, env)
            require(env[name] != 'acc', 'no accumulator aliases', s)
    end = f.body[-1]
    require(loop and isinstance(end, a.Expr) and call(end.value, 'tl', 'store'),
            'end with a masked store after the loop', end)
    ptr, val, mask = _args(end.value, 2, ['mask'])
    require(_expr(ptr, env) == 'ptrOut' and named(val, acc) and _expr(mask, env) == 'maskOut',
            'expected masked output tile with final accumulator', end)


def certificate(parsed, kernel_code: str, block: int) -> str:
    contract(parsed, block)
    try:
        _kernel(kernel_code)
    except (SyntaxError, RecursionError) as exc:
        raise Unsupported('invalid matmul kernel') from exc
    template = Path(__file__).with_name('matmul.lean.in').read_text(encoding='utf8')
    return template.replace('@BM@', str(block))
