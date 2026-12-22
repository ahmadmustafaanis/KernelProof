"""Lower a pure PyTorch row expression to a graph, without importing PyTorch."""
import ast as a

from .frontend import OPS, RESERVED, function, named
from .graph import Graph, SCALAR, binary, input_at, literal, reduce_sum, unary
from .ir import Unsupported, require


_BINARY = {'add': '+', 'sub': '-', 'mul': '*'}
_UNARY = {'abs', 'neg', 'relu', 'square'}


def _integer(node, value):
    return isinstance(node, a.Constant) and type(node.value) is int and node.value == value


def _arguments(call, parameters):
    """Bind only the documented subset, without dropping duplicates or **kwargs."""
    require(len(call.args) <= len(parameters), 'too many arguments', call)
    args = dict(zip(parameters, call.args))
    for kw in call.keywords:
        require(kw.arg in parameters and kw.arg not in args, 'unexpected or repeated keyword', kw)
        args[kw.arg] = kw.value
    require(set(parameters) - args.keys() <= {'keepdim'}, 'missing required argument', call)
    return args


def _call(node, env):
    require(isinstance(node.func, a.Attribute), 'expected torch function or tensor method', node)
    receiver, op = node.func.value, node.func.attr
    if op in ('sum', 'mean'):
        params = ('dim', 'keepdim')
    elif op in _BINARY:
        params = ('other',)
    else:
        require(op in _UNARY, 'unsupported tensor operation', node)
        params = ()

    functional_relu = (op == 'relu' and isinstance(receiver, a.Attribute) and receiver.attr == 'functional'
                       and isinstance(receiver.value, a.Attribute) and receiver.value.attr == 'nn'
                       and named(receiver.value.value, 'torch'))
    if named(receiver, 'torch') or functional_relu:
        args = _arguments(node, ('input',) + params)
        receiver = args['input']
    else:
        args = _arguments(node, params)
    x = _expr(receiver, env)
    require(x.shape != SCALAR, 'expected tensor input', node)
    if op in _UNARY:
        return unary(op, x)
    if op in _BINARY:
        return binary(_BINARY[op], x, _expr(args['other'], env))

    axis = args['dim']
    require(_integer(axis, 1) or (isinstance(axis, a.UnaryOp) and isinstance(axis.op, a.USub)
                                  and _integer(axis.operand, 1)), 'expected dim=1 or dim=-1', axis)
    keep = args.get('keepdim')
    require(keep is None or (isinstance(keep, a.Constant) and type(keep.value) is bool),
            'keepdim must be a literal bool', node)
    total = reduce_sum(x, keepdim=keep is not None and keep.value)
    return unary('divN', total) if op == 'mean' else total


def _expr(node, env):
    if isinstance(node, a.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, a.Constant):
        return literal(node.value)
    if isinstance(node, a.UnaryOp) and isinstance(node.op, a.USub):
        return unary('neg', _expr(node.operand, env))
    if isinstance(node, a.BinOp):
        if isinstance(node.op, a.Pow) and _integer(node.right, 2):
            return unary('square', _expr(node.left, env))
        if type(node.op) in OPS:
            return binary(OPS[type(node.op)], _expr(node.left, env), _expr(node.right, env))
    if isinstance(node, a.Call):
        return _call(node, env)
    raise Unsupported(f"line {getattr(node, 'lineno', '?')}: unsupported reference expression")


def parse(src: str) -> Graph:
    try:
        names, body = function(src, False)
    except (SyntaxError, RecursionError, OverflowError, MemoryError) as exc:
        # ast.parse can report parser stack overflow as MemoryError before AST size checks.
        raise Unsupported('malformed or excessively nested reference') from exc
    require(1 <= len(names) <= 8, 'expected 1–8 matrix inputs')
    env = {name: input_at(i) for i, name in enumerate(names)}
    for stmt in body[:-1]:
        require(isinstance(stmt, a.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], a.Name),
                'expected a simple assignment', stmt)
        name = stmt.targets[0].id
        require(name not in RESERVED and name not in env, 'no reassignment or shadowing', stmt)
        env[name] = _expr(stmt.value, env)
    last = body[-1]
    require(isinstance(last, a.Return) and last.value is not None, 'expected final return', last)
    return Graph('torch', tuple(names), _expr(last.value, env))
