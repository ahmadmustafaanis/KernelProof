"""Static lowering of single-head streaming SDPA and its KV-sharded variant."""
import ast as a
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .frontend import Unsupported, require


@dataclass(frozen=True)
class Reference:
    distributed: bool


_RESERVED = {'tl', 'torch', 'triton', 'dist', 'float', 'range', '__debug__'}


def _path(t):
    if isinstance(t, a.Name):
        return t.id
    if isinstance(t, a.Attribute):
        return _path(t.value) + '.' + t.attr
    return ''


def _functions(src, counts):
    require(type(src) is str and src.isascii() and len(src) <= 16000, 'expected ASCII attention source')
    tree = a.parse(src)
    nodes = list(a.walk(tree))
    require(len(nodes) <= 1600, 'attention AST too large')
    # Reject e.g. decimal underflow to 0 or rounding to the scale exponent.
    for t in nodes:
        if isinstance(t, a.Constant) and type(t.value) is float:
            text = a.get_source_segment(src, t)
            try:
                require(len(text) <= 32 and t.value in (0., .5) and Decimal(text) == t.value,
                        'expected exact 0. or 0.5', t)
            except InvalidOperation as exc:
                raise Unsupported('malformed literal') from exc
    fs = tree.body
    require(len(fs) in counts and all(isinstance(f, a.FunctionDef) for f in fs),
            'expected attention function(s) only')
    names = {f.name for f in fs}
    require(len(names) == len(fs) and not names & _RESERVED, 'duplicate or reserved function name')
    for f in fs:
        args = f.args
        require(not (args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg or args.kwarg
                     or f.returns or getattr(f, 'type_params', None)), 'plain positional parameters only', f)
        params = {x.arg for x in args.args}
        require(len(params) == len(args.args), 'duplicate parameter', f)
        bound = params | {x.id for x in a.walk(f) if isinstance(x, a.Name) and isinstance(x.ctx, a.Store)}
        require(not bound & (names | _RESERVED), 'shadowing a helper, builtin or module', f)
    return fs


def _signature(f, roles, jit=False):
    args = f.args.args
    require(len(args) == len(roles), 'wrong attention arity', f)
    require([_path(d) for d in f.decorator_list] == (['triton.jit'] if jit else []),
            'unexpected decorators', f)
    for i, arg in enumerate(args):
        require((_path(arg.annotation) == 'tl.constexpr' if jit and i >= 8 else arg.annotation is None),
                'only D, BM, BN, PARTIAL must have tl.constexpr annotations', arg)
    return dict(zip((x.arg for x in args), roles))


def _assignment(t):
    require(isinstance(t, a.Assign) and len(t.targets) == 1, 'expected assignment', t)
    return t.targets[0], t.value


def _bind(env, target, role):
    if isinstance(role, tuple):
        require(isinstance(target, a.Tuple) and len(target.elts) == len(role), 'expected tuple unpack', target)
        for t, r in zip(target.elts, role):
            _bind(env, t, r)
    else:
        require(isinstance(target, a.Name) and target.id not in env, 'expected a fresh variable', target)
        env[target.id] = role


def _ret(t):
    require(isinstance(t, a.Return) and t.value, 'expected attention return', t)
    return t.value


def _effect(t):
    require(isinstance(t, a.Expr) and isinstance(t.value, a.Call), 'expected call statement', t)
    return t.value


def _args(t, names=()):
    require(isinstance(t, a.Call) and len(t.keywords) == len(names)
            and all(k.arg == n for k, n in zip(t.keywords, names)), 'unexpected call or keywords', t)
    return [*t.args, *(k.value for k in t.keywords)]


def _literal(t):
    if isinstance(t, a.Constant):
        x = t.value
        if type(x) is int and x in (0, 1, 32):
            return str(x)
        if type(x) is float and x == 0.0:
            return 'zero'
        if x is None:
            return 'none'
        if type(x) is str and x in ('-inf', 'ieee'):
            return x
    if isinstance(t, a.Slice) and t.lower is t.upper is t.step is None:
        return ':'
    if (isinstance(t, a.UnaryOp) and isinstance(t.op, a.USub) and isinstance(t.operand, a.Constant)
            and type(t.operand.value) is float and t.operand.value == 0.5):
        return 'negativeHalf'
    raise Unsupported('unexpected attention literal or indexing')


def _index(t):
    return tuple(map(_literal, t.elts)) if isinstance(t, a.Tuple) else _literal(t)


# Primitive transitions consume semantic roles, not source identifiers. There is
# no generic call or expression fallback. The two sides of a loop are separated
# so e.g. a snapshot of the initial denominator cannot serve as the final one.
_BINARY = {
    ('*', 'pid', 'BM'): 'base', ('+', 'base', 'rows'): 'r', ('+', 'start', 'cols'): 'j',
    ('*', 'rCol', 'D'): 'qBase', ('*', 'jCol', 'D'): 'kvBase',
    ('+', 'qBase', 'dRow'): 'qOffset', ('+', 'kvBase', 'dRow'): 'kvOffset',
    ('<', 'rCol', 'M'): 'qMask', ('<', 'jCol', 'N'): 'kvMask', ('<', 'jRow', 'N'): 'scoreMask',
    ('<', 'r', 'M'): 'rowMask', ('**', 'D', 'negativeHalf'): 'invRoot',
    ('*', 'qk', 'invRoot'): 'score', ('-', 'm', 'nextM'): 'delta',
    ('-', 'masked', 'nextMCol'): 'shifted', ('*', 'acc', 'scaleCol'): 'oldNum',
    ('*', 'z', 'scale'): 'oldDen', ('+', 'oldNum', 'pV'): 'nextAcc',
    ('+', 'oldDen', 'mass'): 'nextZ', ('/', 'acc', 'zCol'): 'normalized',
}
_PTR = {('+', 'Max', 'r'): 'maxPtr', ('+', 'Sum', 'r'): 'sumPtr'}
for _p, _base in [('Q', 'q'), ('Out', 'q'), ('K', 'kv'), ('V', 'kv')]:
    _PTR['+', _p, _base+'Offset'] = _p+'Ptr'
    _PTR['+', _p, _base+'Base'] = _p+'BasePtr'
    _PTR['+', _p+'BasePtr', 'dRow'] = _p+'Ptr'
_BROADCAST = {
    ('r', (':', 'none')): 'rCol', ('d', ('none', ':')): 'dRow',
    ('j', (':', 'none')): 'jCol', ('j', ('none', ':')): 'jRow',
    ('nextM', (':', 'none')): 'nextMCol', ('scale', (':', 'none')): 'scaleCol',
    ('z', (':', 'none')): 'zCol',
}
_PRIMITIVES = {
    ('tl.program_id', '0'): 'pid', ('tl.arange', '0', 'BM'): 'rows',
    ('tl.arange', '0', 'BN'): 'cols', ('tl.arange', '0', 'D'): 'd',
    ('float', '-inf'): 'bottom', ('tl.full', ('BM',), 'bottom', 'fp32'): 'initM',
    ('tl.zeros', ('BM',), 'fp32'): 'initZ', ('tl.zeros', ('BM', 'D'), 'fp32'): 'initAcc',
    ('tl.load', 'QPtr', 'qMask', 'zero'): 'q', ('tl.load', 'KPtr', 'kvMask', 'zero'): 'k',
    ('tl.load', 'VPtr', 'kvMask', 'zero'): 'v', ('tl.trans', 'k'): 'kt',
    ('tl.dot', 'q', 'kt', 'ieee'): 'qk', ('tl.dot', 'p', 'v', 'ieee'): 'pV',
    ('tl.where', 'scoreMask', 'score', 'bottom'): 'masked', ('tl.max', 'masked', '1'): 'tileMax',
    ('tl.maximum', 'm', 'tileMax'): 'nextM', ('tl.maximum', 'tileMax', 'm'): 'nextM',
    ('tl.exp', 'delta'): 'scale', ('tl.exp', 'shifted'): 'p', ('tl.sum', 'p', '1'): 'mass',
}


def _expr(t, env):
    def visit(x):
        return _expr(x, env)
    if isinstance(t, a.Name):
        require(t.id in env, 'unknown or unavailable variable', t)
        return env[t.id]
    if isinstance(t, a.Tuple):
        shape = tuple(map(visit, t.elts))
        require(shape in (('BM',), ('BM', 'D')), 'unsupported tile shape', t)
        return shape
    if _path(t) == 'tl.float32':
        return 'fp32'
    if isinstance(t, a.Subscript):
        role = _BROADCAST.get((visit(t.value), _index(t.slice)))
    elif isinstance(t, a.Call):
        op = _path(t.func)
        kw = ('input_precision',) if op == 'tl.dot' else ()
        if op == 'tl.load' and t.keywords:
            kw = ('mask', 'other') if len(t.args) == 1 else ('other',)
        if op in ('tl.sum', 'tl.max', 'tl.program_id') and t.keywords:
            kw = ('axis',)
        role = _PRIMITIVES.get((op, *map(visit, _args(t, kw))))
    elif isinstance(t, a.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], a.Lt):
        role = _BINARY.get(('<', visit(t.left), visit(t.comparators[0])))
    elif isinstance(t, a.BinOp):
        op = {a.Add: '+', a.Sub: '-', a.Mult: '*', a.Div: '/', a.Pow: '**'}.get(type(t.op))
        x, y = visit(t.left), visit(t.right)
        role = _PTR.get((op, x, y)) or _BINARY.get((op, x, y))
        if not role and op in ('+', '*'):
            role = _BINARY.get((op, y, x))
    else:
        return _literal(t)
    require(role, 'unsupported attention operation, address, mask or data dependency', t)
    return role


def _stores(body, env, partial):
    required = ({('maxPtr', 'm', 'rowMask'), ('sumPtr', 'z', 'rowMask'), ('OutPtr', 'acc', 'qMask')}
                if partial else {('OutPtr', 'normalized', 'qMask')})
    for stmt in body:
        t = _effect(stmt)
        require(_path(t.func) == 'tl.store', 'only attention stores allowed', t)
        args = _args(t, ('mask',) if t.keywords else ())
        store = tuple(_expr(x, env) for x in args)
        require(store in required, 'unexpected or duplicate attention store', t)
        required.remove(store)
    require(not required, 'missing attention store')


def _kernel(f, distributed):
    env = _signature(f, 'Q K V Out Max Sum M N D BM BN PARTIAL'.split(), True)
    loops = [i for i, t in enumerate(f.body) if isinstance(t, a.For)]
    require(len(loops) == 1, 'expected a single KV loop')
    i = loops[0]
    loop = f.body[i]
    states = {}
    init = {'initM': 'm', 'initZ': 'z', 'initAcc': 'acc'}
    for stmt in f.body[:i]:
        target, rhs = _assignment(stmt)
        role = _expr(rhs, env)
        require(isinstance(target, a.Name) and target.id not in states and target.id not in env,
                'expected fresh setup variable', stmt)
        if role in init:
            states[target.id] = init.pop(role)
        else:
            env[target.id] = role
    require(not init, 'missing streaming state')
    require(not loop.orelse and isinstance(loop.iter, a.Call) and _path(loop.iter.func) == 'range'
            and [_expr(x, env) for x in _args(loop.iter)] == ['0', 'N', 'BN'], 'expected range(0,N,BN)', loop)
    outer = env | states
    inner = outer.copy()
    _bind(inner, loop.target, 'start')
    for stmt in loop.body:
        target, rhs = _assignment(stmt)
        require(isinstance(target, a.Name) and target.id not in env and target.id != loop.target.id,
                'cannot overwrite a loop invariant or induction variable', stmt)
        inner[target.id] = _expr(rhs, inner)
    for name, state in states.items():
        require(inner[name] == {'acc': 'nextAcc', 'm': 'nextM', 'z': 'nextZ'}[state],
                'loop must carry the updated maximum, denominator and numerator', loop)
    tail = f.body[i+1:]
    if len(tail) == 1 and isinstance(tail[0], a.If):
        require(_expr(tail[0].test, env) == 'PARTIAL', 'branch only on PARTIAL', tail[0])
        _stores(tail[0].body, outer, True)
        _stores(tail[0].orelse, outer, False)
    else:
        _stores(tail, outer, distributed)


# Host primitives are checked in effect order, with positional tensor roles.
def _name(t, env):
    require(isinstance(t, a.Name) and t.id in env, 'expected known tensor or shape', t)
    return env[t.id]


def _call(t, op, n, kw=()):
    args = _args(t, kw)
    require(_path(t.func) == op and len(args) == n, f'expected {op}', t)
    return args


def _sdpa(f):
    env = _signature(f, 'qkv')
    for stmt in f.body[:-1]:
        target, rhs = _assignment(stmt)
        _bind(env, target, _ref_expr(rhs, env))
    require(_ref_expr(_ret(f.body[-1]), env) == 'result', 'expected unbatched SDPA result')


def _ref_expr(t, env):
    if isinstance(t, a.Name):
        return _name(t, env)
    if isinstance(t, a.Subscript):
        x, index = _ref_expr(t.value, env), _index(t.slice)
        if x in ('q', 'k', 'v') and index == ('none', 'none'):
            return x+'4d'
        if x == 'sdpa' and index == ('0', '0'):
            return 'result'
        raise Unsupported('expected singleton batch and head')
    args = _call(t, 'torch.nn.functional.scaled_dot_product_attention', 3)
    require([_ref_expr(x, env) for x in args] == ['q4d', 'k4d', 'v4d'], 'expected Q,K,V order', t)
    return 'sdpa'


def _gather(f, helper):
    env = _signature(f, 'qkv')
    require(len(f.body) == 5, 'expected two allocations, gathers, and return')
    for stmt in f.body[:2]:
        target, rhs = _assignment(stmt)
        require(isinstance(rhs, a.ListComp) and len(rhs.generators) == 1, 'expected per-rank list', rhs)
        gen = rhs.generators[0]
        require(not gen.ifs and not gen.is_async and isinstance(gen.target, a.Name)
                and gen.target.id not in env, 'expected fresh rank index', rhs)
        _call(_call(gen.iter, 'range', 1)[0], 'dist.get_world_size', 0)
        x = _name(_call(rhs.elt, 'torch.empty_like', 1)[0], env)
        require(x in ('k', 'v'), 'allocate keys or values', rhs)
        _bind(env, target, x+'s')
    pending = {('ks', 'k'), ('vs', 'v')}
    for stmt in f.body[2:4]:
        pair = tuple(_name(t, env) for t in _call(_effect(stmt), 'dist.all_gather', 2))
        require(pair in pending, 'wrong or duplicate gather', stmt)
        pending.remove(pair)
    q, k, v = _call(_ret(f.body[-1]), helper, 3)
    require(_name(q, env) == 'q' and _name(_call(k, 'torch.cat', 1)[0], env) == 'ks'
            and _name(_call(v, 'torch.cat', 1)[0], env) == 'vs', 'expected attention on gathered KV')


def parse_reference(src: str) -> Reference:
    try:
        fs = _functions(src, (1, 2))
        _sdpa(fs[-1])
        if len(fs) == 2:
            _gather(fs[0], fs[1].name)
        return Reference(len(fs) == 2)
    except (SyntaxError, RecursionError, OverflowError) as exc:
        raise Unsupported('invalid attention reference') from exc


def _method(t, env, owner, attr, n):
    args = _args(t)
    require(isinstance(t.func, a.Attribute) and t.func.attr == attr and _name(t.func.value, env) == owner
            and len(args) == n, f'expected {owner}.{attr}', t)
    return args


def _shape(t, env, role):
    require(isinstance(t, a.Attribute) and t.attr == 'shape' and _name(t.value, env) == role,
            'incorrect tensor shape', t)


def _launch(f, kernel):
    env = _signature(f, 'qkv')
    require(len(f.body) == 6, 'expected shape, three allocations, launch and tuple return')
    target, rhs = _assignment(f.body[0])
    _shape(rhs, env, 'q')
    _bind(env, target, ('M', 'D'))
    for stmt in f.body[1:4]:
        target, rhs = _assignment(stmt)
        if isinstance(rhs, a.Call) and _path(rhs.func) == 'torch.empty_like':
            src = _name(_call(rhs, 'torch.empty_like', 1)[0], env)
            require(src in ('q', 'm'), 'incorrect allocation', rhs)
            role = 'acc' if src == 'q' else 'z'
        else:
            shape, = _method(rhs, env, 'q', 'new_empty', 1)
            require(isinstance(shape, a.Tuple) and len(shape.elts) == 1 and _name(shape.elts[0], env) == 'M',
                    'expected one maximum per query', rhs)
            role = 'm'
        _bind(env, target, role)
    launch = _effect(f.body[4])
    sub = launch.func
    require(isinstance(sub, a.Subscript) and _path(sub.value) == kernel and isinstance(sub.slice, a.Tuple)
            and len(sub.slice.elts) == 1, 'expected 1-D FlashAttention launch', launch)
    rows, tile = _call(sub.slice.elts[0], 'triton.cdiv', 2)
    require(_name(rows, env) == 'M' and _literal(tile) == '32', 'wrong launch grid')
    args = _args(launch)
    require(len(args) == 12 and [_name(x, env) for x in args[:7]] == ['q','k','v','acc','m','z','M']
            and isinstance(args[7], a.Subscript) and _index(args[7].slice) == '0'
            and _name(args[8], env) == 'D' and _literal(args[9]) == _literal(args[10]) == '32'
            and isinstance(args[11], a.Constant) and args[11].value is True, 'incorrect partial launch', launch)
    _shape(args[7].value, env, 'k')
    result = _ret(f.body[-1])
    require(isinstance(result, a.Tuple) and [_name(x, env) for x in result.elts] == ['acc', 'm', 'z'],
            'return partial numerator, maximum, denominator')


def _collect(stmt, env, op):
    x, method = _call(_effect(stmt), 'dist.all_reduce', 2, ('op',))
    require(_path(method) == 'dist.ReduceOp.'+op, f'expected {op} collective', method)
    return _name(x, env)


def _column(t, env, role):
    require(isinstance(t, a.Subscript) and _index(t.slice) == (':', 'none')
            and _name(t.value, env) == role, 'expected row-wise broadcast', t)


def _merge(f, partial):
    env = _signature(f, 'qkv')
    b = f.body
    require(len(b) == 9, 'expected local statistics, MAX, rescaling, SUMs, normalization')
    target, rhs = _assignment(b[0])
    require([_name(x, env) for x in _call(rhs, partial, 3)] == list('qkv'), 'wrong partial inputs')
    _bind(env, target, ('acc', 'm', 'z'))
    target, rhs = _assignment(b[1])
    _method(rhs, env, 'm', 'clone', 0)
    _bind(env, target, 'global')
    require(_collect(b[2], env, 'MAX') == 'global', 'reduce cloned maximum')
    target, rhs = _assignment(b[3])
    delta, = _call(rhs, 'torch.exp', 1)
    require(isinstance(delta, a.BinOp) and isinstance(delta.op, a.Sub) and _name(delta.left, env) == 'm'
            and _name(delta.right, env) == 'global', 'wrong rescaling exponent')
    _bind(env, target, 'scale')
    for stmt, role in zip(b[4:6], ('acc', 'z')):
        factor, = _method(_effect(stmt), env, role, 'mul_', 1)
        if role == 'acc':
            _column(factor, env, 'scale')
        else:
            require(_name(factor, env) == 'scale', 'wrong denominator rescaling')
    require({_collect(stmt, env, 'SUM') for stmt in b[6:8]} == {'acc', 'z'}, 'reduce both statistics')
    result = _ret(b[-1])
    require(isinstance(result, a.BinOp) and isinstance(result.op, a.Div) and _name(result.left, env) == 'acc',
            'wrong final normalization')
    _column(result.right, env, 'z')


def _validate(parsed, block):
    require(type(parsed) is Reference and type(parsed.distributed) is bool, 'expected attention reference')
    require(type(block) is int and block in (32, 64, 128, 256, 512, 1024), 'unsupported block')


def certificate(parsed, kernel_code: str, block: int) -> str:
    _validate(parsed, block)
    try:
        fs = _functions(kernel_code, (3,) if parsed.distributed else (1,))
        _kernel(fs[0], parsed.distributed)
        if parsed.distributed:
            _launch(fs[1], fs[0].name)
            _merge(fs[2], fs[1].name)
    except (SyntaxError, RecursionError, OverflowError) as exc:
        raise Unsupported('invalid attention kernel') from exc
    end = 'flash_merge.lean.in' if parsed.distributed else 'flash_local.lean.in'
    return ''.join(Path(__file__).with_name(name).read_text(encoding='utf8')
                   for name in ('flash.lean.in', end)) + '\n#print axioms safety\n#print axioms correct\n'


def contract(parsed, block: int) -> str:
    _validate(parsed, block)
    common = ('Exact real noncausal single-head SDPA, not IEEE. Positive exp, exp(x-y)*exp(y)=exp(x); '
              'exact dots and shared 1/sqrt(32). Disjoint finite contiguous Q[M,32], K,V[N,32], fresh outputs. '
              'M,N > 0, (max(M,N)+31)*32 <= 2^31. D=BM=BN=32 regardless of block. '
              'Grid=(ceil(M/32),); Q,K,V,Out,Max,Sum,M,N,D,BM,BN,PARTIAL. ')
    if parsed.distributed:
        return common + ('PARTIAL=True; identical queries, nonempty world, equal N per rank. Fresh Max,Sum[M]. '
                         'Synchronous exact rank-ordered gathers and elementwise MAX/SUM all-reduces.')
    return common + 'PARTIAL=False, Max and Sum unused.'


def prompt(parsed, block: int) -> str:
    text = ('Return only raw Python source, no imports or comments. ' + contract(parsed, block) +
            ' Write @triton.jit def flash_kernel(Q,K,V,Out,Max,Sum,M,N,D: tl.constexpr,BM: tl.constexpr,'
            'BN: tl.constexpr,PARTIAL: tl.constexpr). r=tl.program_id(0)*BM+tl.arange(0,BM); '
            'd=tl.arange(0,D). Load Q with r[:,None]*D+d[None,:], mask r[:,None]<M, other 0. '
            'Initialize m=tl.full((BM,),float("-inf"),tl.float32), z and acc via tl.zeros shapes (BM,) '
            'and (BM,D), tl.float32. for start in range(0,N,BN): j=start+tl.arange(0,BN); load K,V '
            'like Q with j,N. scores=tl.dot(q,tl.trans(k),input_precision="ieee")*(D**-0.5); '
            'mask with tl.where(j[None,:]<N,scores,float("-inf")); new_m=tl.maximum(m,tl.max(scores,1)); '
            'scale=tl.exp(m-new_m); p=tl.exp(scores-new_m[:,None]); acc=acc*scale[:,None]+'
            'tl.dot(p,v,input_precision="ieee"); z=z*scale+tl.sum(p,1); m=new_m. '
            'After loop store with Q offsets and mask. ')
    if not parsed.distributed:
        return text + 'Store acc/z[:,None] into Out.'
    return text + ('Store acc into Out and m,z at Max+r, Sum+r with r<M. Append def partial_flash(q,k,v): '
                   'rows,d=q.shape; acc=torch.empty_like(q); m=q.new_empty((rows,)); z=torch.empty_like(m); '
                   'flash_kernel[(triton.cdiv(rows,32),)](q,k,v,acc,m,z,rows,k.shape[0],d,32,32,True); '
                   'return acc,m,z. Append def distributed_flash(q,k,v): acc,m,z=partial_flash(q,k,v); '
                   'g=m.clone(); dist.all_reduce(g,op=dist.ReduceOp.MAX); scale=torch.exp(m-g); '
                   'acc.mul_(scale[:,None]); z.mul_(scale); dist.all_reduce(acc,op=dist.ReduceOp.SUM); '
                   'dist.all_reduce(z,op=dist.ReduceOp.SUM); return acc/z[:,None].')
