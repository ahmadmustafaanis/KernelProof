"""Fail-closed Python AST recognizer. No user names or text reach Lean."""
import ast as a
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import operator


class Unsupported(ValueError):
    pass


def require(condition, message, node=None):
    if not condition:
        line = getattr(node, 'lineno', None)
        raise Unsupported(f'line {line}: {message}' if line else message)


def reject_underflow(src, tree):
    """AST float values can erase a nonzero padding literal such as 1e-999."""
    for node in a.walk(tree):
        if isinstance(node, a.Constant) and type(node.value) is float and node.value == 0:
            try:
                require(Decimal(a.get_source_segment(src, node)) == 0,
                        'nonzero decimal rounds to zero; use exact padding', node)
            except InvalidOperation as exc:
                raise Unsupported('malformed decimal') from exc


def function(src, kernel, length='N'):
    require(type(src) is str and src.isascii() and len(src) <= 12000,
            'expected ASCII source up to 12000 characters')
    tree = a.parse(src)
    require(sum(1 for _ in a.walk(tree)) <= 600, 'AST too large')
    reject_underflow(src, tree)
    require(len(tree.body) == 1 and isinstance(tree.body[0], a.FunctionDef),
            'provide one function, without imports or launcher')
    f = tree.body[0]
    args = f.args
    require(not (args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg
                 or args.kwarg or f.returns or getattr(f, 'type_params', None)),
            'only plain positional parameters allowed')
    names = [arg.arg for arg in args.args]
    require(len(set(names)) == len(names), 'duplicate parameter')
    if kernel:
        require([a.unparse(d) for d in f.decorator_list] == ['triton.jit'], 'use @triton.jit')
        require(len(names) >= 4 and names[-2:] == [length, 'BLOCK'] and args.args[-1].annotation
                and a.unparse(args.args[-1].annotation) == 'tl.constexpr',
                f'end signature with output_ptr, {length}, BLOCK: tl.constexpr')
    else:
        require(not f.decorator_list, 'no reference decorators')
    require(not any(arg.annotation for arg in (args.args[:-1] if kernel else args.args)),
            'unexpected type annotation')
    require(not RESERVED.intersection(names + [f.name]), 'reserved name shadowed')
    return names, f.body


RESERVED = {'tl', 'torch', 'triton', '__debug__'}
OPS = {a.Add: '+', a.Sub: '-', a.Mult: '*'}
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
        return f'({self.left.lean(index)} {self.op} {self.right.lean(index)})'


def binary(op, x, y, node):
    require(isinstance(x, Value) and isinstance(y, Value), 'expected tensor arithmetic', node)
    size = x.size + y.size + 1
    require(size <= 128, 'expanded expression too large', node)
    return Value(op, x, y, size, x.tensor or y.tensor)


def named(node, name):
    return isinstance(node, a.Name) and node.id == name


def call(node, mod, name):
    return (isinstance(node, a.Call) and isinstance(node.func, a.Attribute)
            and named(node.func.value, mod) and node.func.attr == name)


def zero(node):
    return isinstance(node, a.Constant) and type(node.value) is int and node.value == 0


class Parser:
    def __init__(self, src, kernel, length='N'):
        self.names, self.body = function(src, kernel, length)
        self.length = length
        self.kernel = kernel
        self.inputs = self.names[:-3] if kernel else self.names
        require(1 <= len(self.inputs) <= 8, 'expected 1–8 tensor inputs')
        self.env = {} if kernel else {x: Value('input', i) for i, x in enumerate(self.inputs)}

    def assignments(self, statements):
        for stmt in statements:
            require(isinstance(stmt, a.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], a.Name), 'expected a simple assignment', stmt)
            name = stmt.targets[0].id
            require(name not in RESERVED and name not in self.names and name not in self.env,
                    'no reassignment or shadowing', stmt)
            self.env[name] = self.expr(stmt.value)

    def parse(self):
        self.assignments(self.body[:-1])
        last = self.body[-1]
        if self.kernel:
            require(isinstance(last, a.Expr) and call(last.value, 'tl', 'store'),
                    'end with one tl.store', last)
            node = last.value
            self.memory(node, False)
            result = self.expr(node.args[1])
        else:
            require(isinstance(last, a.Return), 'expected return', last)
            result = self.expr(last.value)
        require(isinstance(result, Value) and result.tensor, 'expected tensor result', last)
        return result

    def memory(self, node, load):
        require(len(node.args) == (1 if load else 2), 'use keyword mask=', node)
        ptr = node.args[0]
        require(isinstance(ptr, a.BinOp) and isinstance(ptr.op, a.Add)
                and isinstance(ptr.left, a.Name) and self.expr(ptr.right) == 'offset',
                'address must be pointer + canonical offsets', node)
        name = ptr.left.id
        require(name in self.inputs if load else name == self.names[-3],
                'load only inputs; store only output', node)
        kw = {k.arg: k.value for k in node.keywords}
        require(len(kw) == len(node.keywords) and 'mask' in kw and self.expr(kw['mask']) == 'mask'
                and (len(kw) == 1 or (load and len(kw) == 2 and 'other' in kw and zero(kw['other']))),
                'require mask=offsets < N; only optional load other=0', node)
        return name

    def expr(self, n):
        if isinstance(n, a.Name) and n.id in self.env:
            return self.env[n.id]
        if isinstance(n, a.Constant) and type(n.value) is int and n.value <= 32767:
            return Value('int', n.value, tensor=False)
        if isinstance(n, a.UnaryOp) and isinstance(n.op, a.USub):
            return binary('-', Value('int', 0, tensor=False), self.expr(n.operand), n)
        if isinstance(n, a.BinOp) and type(n.op) in OPS:
            x, y = self.expr(n.left), self.expr(n.right)
            if self.kernel:
                if isinstance(n.op, a.Mult) and (x, y) in [('pid', 'block'), ('block', 'pid')]:
                    return 'base'
                if isinstance(n.op, a.Add) and (x, y) in [('base', 'lane'), ('lane', 'base')]:
                    return 'offset'
            return binary(OPS[type(n.op)], x, y, n)
        if not self.kernel:
            for name, op in [('add', '+'), ('sub', '-'), ('mul', '*')]:
                if call(n, 'torch', name) and len(n.args) == 2 and not n.keywords:
                    x = self.expr(n.args[0])
                    require(isinstance(x, Value) and x.tensor, 'first argument must be a tensor', n)
                    return binary(op, x, self.expr(n.args[1]), n)
        else:
            if named(n, 'BLOCK'):
                return 'block'
            if call(n, 'tl', 'program_id') and a.unparse(n) in ('tl.program_id(0)', 'tl.program_id(axis=0)'):
                return 'pid'
            if call(n, 'tl', 'arange') and a.unparse(n) == 'tl.arange(0, BLOCK)':
                return 'lane'
            if isinstance(n, a.Compare):
                require(len(n.ops) == 1 and isinstance(n.ops[0], a.Lt)
                        and named(n.comparators[0], self.length) and self.expr(n.left) == 'offset',
                        f'mask must be offsets < {self.length} (strict upper bound)', n)
                return 'mask'
            if call(n, 'tl', 'load'):
                return Value('input', self.inputs.index(self.memory(n, True)))
        raise Unsupported(f"line {getattr(n, 'lineno', '?')}: unsupported {type(n).__name__}; "
                          'use defined locals, +, -, *, and canonical masked indexing')
