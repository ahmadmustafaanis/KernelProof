"""Clang CUDA AST -> direct, single-owner row scans and an optional final map."""
import re

from . import cuda
from .cuda import children, declaration, dtype, operator, statements, strip
from .graph import Access, Expr, Graph, binary, input_at, literal, reduce_sum, unary
from .ir import Unsupported, require


def _zero(node):
    node = strip(node)
    require(node.get('kind') == 'IntegerLiteral' and node['value'] == '0', 'expected integer zero')


def _initializer(var):
    require(var.get('kind') == 'VarDecl' and var.get('name') and var['name'] not in cuda.BUILTINS
            and not var.get('tls') and var.get('init') == 'c', 'use plain local declarations with = initializers')
    return children(var, 1)[0]


class _Scans(cuda.Kernel):
    def __init__(self, source):
        self.text, params, self.body = cuda.parse(source)
        # Clang adjusts array parameters to pointers and may omit expressions
        # from declarators. Permit only a plain parameter list in the header.
        header, _, body = self.text[len(cuda.PRELUDE):].partition('{')
        require(re.fullmatch(r'\s*(?:extern\s+"C"\s+)?__global__\s+void\s+\w+\s*\([\w\s,*]+\)\s*', header)
                and not re.search(r'\bauto\b', body),
                'use plain pointer parameters and explicit types')
        self.inputs = tuple(p['name'] for p in params[:-2])
        types = ['const float *'] * len(self.inputs) + ['float *', 'int']
        require([p['type']['qualType'] for p in params] == types,
                'expected const float* inputs, float* output, int width')
        self.names = {p['name'] for p in params}
        self.env = {p['id']: i for i, p in enumerate(params[:-1])}
        self.env[params[-1]['id']] = 'n'
        self.reads = []
        self.fresh = set()  # IDs of zero-initialized floats never read or updated

    def index(self, node):
        # M*N <= INT_MAX bounds both intermediate products and final indices.
        # Only an active counted loop binds 'j', hence only it can form 'cell'.
        node = strip(node)
        if node.get('kind') in ('DeclRefExpr', 'MemberExpr'):
            role = self.role(node)
            require(role in ('t', 'p', 'n', 'j', 'base', 'cell'), 'expected a row index or launch coordinate')
            return role
        if node.get('kind') == 'BinaryOperator' and dtype(node) in cuda.INDEX:
            roles = {self.index(arg) for arg in children(node, 2)}
            if node.get('opcode') == '*' and roles == {'p', 'n'}:
                return 'base'
            if node.get('opcode') == '+' and roles == {'base', 'j'}:
                return 'cell'
        raise Unsupported('expected blockIdx.x, threadIdx.x or row*n+j with integer aliases')

    def value(self, node):
        node = strip(node)
        kind, op = node.get('kind'), node.get('opcode')
        if kind == 'DeclRefExpr':
            data = self.role(node)
            require(isinstance(data, Expr), 'expected a float temporary or completed sum')
            self.fresh.discard(node['referencedDecl']['id'])
            return data
        if kind == 'ArraySubscriptExpr':
            slot, idx = self.address(node)
            require(type(slot) is int and 0 <= slot < len(self.inputs) and self.index(idx) == 'cell',
                    'read only input[row*n+j] inside a counted loop')
            self.reads.append(Access(slot, 'cell', 'live'))
            return input_at(slot)
        if kind in ('IntegerLiteral', 'FloatingLiteral'):
            num = self.literal(node)
            require(num.denominator == 1, 'use small integer data literals')
            return literal(int(num))
        if kind == 'CallExpr':
            callee, *args = children(node)
            fn = self.role(callee)
            if fn == 'fabsf' and len(args) == 1:
                return unary('abs', self.value(args[0]))
            if fn == 'fmaxf' and len(args) == 2:
                x, y = map(self.value, args)
                if x == literal(0):
                    x, y = y, x
                require(y == literal(0), 'expected fmaxf(value, 0.0f)')
                return unary('relu', x)
            raise Unsupported('unsupported CUDA graph call')
        if kind == 'UnaryOperator' and op == '-' and dtype(node) in ('int', 'float'):
            arg, = children(node, 1)
            return unary('neg', self.value(arg))
        if kind == 'BinaryOperator' and dtype(node) == 'float':
            x, y = children(node, 2)
            if op == '/':
                require(self.index(y) == 'n', 'only floating-point division by width is supported')
                return unary('divN', self.value(x))
            if op in ('+', '-', '*'):
                return binary(op, self.value(x), self.value(y))
        raise Unsupported('use float arithmetic with +, -, *, unary minus or / n')

    def locals(self, stmt):
        require(stmt.get('kind') == 'DeclStmt' and children(stmt), 'expected initialized local declarations')
        for var in children(stmt):
            rhs = _initializer(var)
            if dtype(var) == 'int':
                self.bind(var, self.index(rhs))
            else:
                require(dtype(var) == 'float', 'use int indices and float values')
                data = self.value(rhs)
                self.bind(var, data)
                if (var['type']['qualType'] == 'float' and data == literal(0)
                        and strip(rhs).get('kind') in ('IntegerLiteral', 'FloatingLiteral')):
                    self.fresh.add(var['id'])

    def owner(self):
        pos = 0
        while pos < len(self.body) and self.body[pos].get('kind') == 'DeclStmt':
            self.locals(self.body[pos])
            pos += 1
        require(pos < len(self.body) and self.body[pos].get('kind') == 'IfStmt', 'guard work with threadIdx.x == 0')
        cond, branch = children(self.body[pos], 2)
        cond = strip(cond)
        op = cond.get('opcode')
        require(op in ('==', '!='), 'compare threadIdx.x to zero')
        lhs, rhs = operator(cond, op)
        require(self.index(lhs) == 't', 'test threadIdx.x, not a row or width')
        _zero(rhs)
        if op == '==':
            require(pos + 1 == len(self.body), 'keep the entire computation in the owner branch')
            return statements(branch)
        early = statements(branch)
        require(len(early) == 1 and early[0].get('kind') == 'ReturnStmt' and not children(early[0]),
                'non-owner threads must return immediately')
        return self.body[pos+1:]

    def loop(self, stmt):
        require(stmt.get('kind') == 'ForStmt', 'expected a counted scan')
        init, placeholder, cond, inc, body = children(stmt, 5)
        counter = declaration(init)
        require(not placeholder and counter['type']['qualType'] == 'int', 'expected for (int j=0; j<n; ++j)')
        _zero(_initializer(counter))
        self.bind(counter, 'j')
        lhs, rhs = operator(strip(cond), '<')
        require(self.index(lhs) == 'j' and self.index(rhs) == 'n', 'expected j < n')
        inc = strip(inc)
        require(inc.get('kind') == 'UnaryOperator' and inc.get('opcode') == '++'
                and self.role(children(inc, 1)[0]) == 'j', 'increment the induction variable by one')
        return statements(body)

    def scan(self, stmt):
        outer, names = self.env.copy(), self.names.copy()
        sums = {}
        for step in self.loop(stmt):
            if step.get('kind') == 'DeclStmt':
                self.locals(step)
                continue
            lhs, rhs = operator(step, '+=', 'CompoundAssignOperator')
            lhs = strip(lhs)
            require(lhs.get('kind') == 'DeclRefExpr', 'accumulate into a local float')
            target = lhs['referencedDecl']['id']
            require(target in outer and target not in sums, 'update each outer accumulator exactly once')
            sums[target] = reduce_sum(self.value(rhs))
        # Check *after* visiting all reads, including aliases before this loop
        # and reads preceding/following an update in the same iteration. Publish
        # all sums together so only later scans can depend on these results.
        require(sums and sums.keys() <= self.fresh, 'accumulators must start at zero and be independent')
        self.fresh.difference_update(sums)
        self.env, self.names = outer | sums, names

    def lower(self):
        body = self.owner()
        require(body, 'missing owner computation')
        for stmt in body[:-1]:
            if stmt.get('kind') == 'ForStmt':
                self.scan(stmt)
            else:
                self.locals(stmt)
        final = body[-1]
        if final.get('kind') == 'ForStmt':
            steps = self.loop(final)
            require(steps, 'missing output store')
            for step in steps[:-1]:
                self.locals(step)
            final = steps[-1]
            address, access = 'cell', Access(len(self.inputs), 'cell', 'live')
        else:
            address, access = 'p', Access(len(self.inputs), 'row', 'owner')
        dest, rhs = operator(final, '=')
        slot, idx = self.address(dest)
        require(slot == len(self.inputs) and self.index(idx) == address,
                'write out[row] once or out[row*n+j] in the final counted loop')
        output = self.value(rhs)
        return Graph('cuda', self.inputs, output, tuple(self.reads), access)


def parse(src: str) -> Graph:
    return _Scans(src).lower()
