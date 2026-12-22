"""Restricted CUDA C++ lowering via Clang's CUDA JSON AST. No code generation."""
from fractions import Fraction
import json
import os
import re
import shutil
import subprocess
import tempfile

from . import ir
from .frontend import Value, Unsupported, binary, require

# No headers, SDK, compiler driver, plugins, architecture-specific code or linker.
PRELUDE = '''#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
struct KPDim { unsigned x,y,z; };
extern const __device__ KPDim blockDim, blockIdx, threadIdx;
extern __device__ float rsqrtf(float);
extern __device__ float fabsf(float);
extern __device__ float fmaxf(float, float);
extern __device__ void __syncthreads();
'''
BUILTINS = {'blockDim', 'blockIdx', 'threadIdx', 'rsqrtf', 'fabsf', 'fmaxf', '__syncthreads'}
INDEX = {'int', 'unsigned int'}


def screen(src):
    require(type(src) is str and src.isascii() and len(src) <= 12000, 'expected short ASCII CUDA source')
    # Reject line splicing and trigraphs before removing comments. Only the
    # sanitized text goes to Clang. No arbitrary string or header-name tokens.
    require(not any(x in src for x in ('\\', '??', '\x00', '\r')), 'unsupported CUDA escape or control')
    src = re.sub(r'//[^\n]*|/\*.*?\*/', lambda m: ' ' + '\n'*m[0].count('\n'), src, flags=re.S)
    match = re.match(r'\s*(?:extern\s+"C"\s+)?__global__\s+void\s+', src)
    require(match, 'expected [extern "C"] __global__ void kernel(...)')
    body = src[match.end():]
    require(re.fullmatch(r'[a-zA-Z0-9_ \t\n.,;(){}\[\]+*/<>!=?:\-]+', body)
            and '::' not in body and '[[' not in body,
            'directives, strings, attributes and non-fragment punctuation are forbidden')
    # Prevent deeply nested expression dumps from growing quadratically.
    require(len(re.findall(r'\w+|[^\s\w]', body)) <= 700, 'CUDA token budget exceeded')
    for word in re.findall(r'[A-Za-z_]\w*', body):
        require((not word.startswith('_') or word in ('__restrict__', '__restrict', '__shared__', '__syncthreads'))
                and word not in {'import', 'module', 'asm', 'template', 'extern', 'class', 'struct',
                                 'namespace', 'constexpr', 'consteval', 'union', 'operator', 'KPDim'},
                f'unsupported CUDA token: {word[:50]}')
    return PRELUDE + src


def parse(src):
    text = screen(src)
    clang = shutil.which('clang++')
    if not clang:
        raise FileNotFoundError('clang++ is required for backend="cuda"')
    with tempfile.TemporaryDirectory() as wd:
        proc = subprocess.run([os.path.abspath(clang), '-cc1', '-x', 'cuda', '-std=c++17',
                               '-nostdsysteminc', '-nobuiltininc', '-undef', '-Werror',
                               '-fsyntax-only', '-ast-dump=json', '-'], input=text,
                              capture_output=True, text=True, cwd=wd, env={'TMPDIR': wd}, timeout=8)
    if proc.returncode < 0:
        raise OSError('Clang terminated abnormally')
    if proc.returncode:
        if '<stdin>:' not in proc.stderr:
            raise OSError('Clang CUDA AST unavailable: ' + proc.stderr[:300])
        raise Unsupported('Clang: ' + proc.stderr.splitlines()[0][:350])
    try:
        decls = json.loads(proc.stdout)['inner']
    except (ValueError, KeyError) as exc:
        raise OSError('invalid Clang AST response') from exc
    require(len(decls) >= 2 and decls[-2].get('name') == '__syncthreads'
            and decls[-2]['loc']['offset'] < len(PRELUDE), 'provide exactly one kernel')
    f = decls[-1]
    if f['kind'] == 'LinkageSpecDecl':
        require(f.get('language') == 'C', 'only extern "C" accepted')
        f, = children(f, 1)
    require(f['kind'] == 'FunctionDecl' and f.get('name') not in BUILTINS and not f.get('variadic'),
            'expected one global kernel definition')
    params, body, attrs = [], [], []
    for node in children(f):
        if node['kind'] == 'ParmVarDecl':
            require(not children(node) and node.get('name') and node['name'] not in BUILTINS,
                    'plain named parameters only')
            params.append(node)
        elif node['kind'] == 'CompoundStmt':
            body.append(node)
        else:
            attrs.append(node['kind'])
    require(attrs == ['CUDAGlobalAttr'] and len(body) == 1 and 3 <= len(params) <= 10,
            'expected __global__ void with 1–8 inputs, output, length')
    return text, params, children(body[0])


def children(node, count=None):
    items = node.get('inner', [])
    require(count is None or len(items) == count, 'unexpected arguments or control flow')
    return items


def dtype(node):
    return node.get('type', {}).get('qualType', '').removeprefix('const ')


def strip(node):
    while node.get('kind') in ('ParenExpr', 'ImplicitCastExpr'):
        if node['kind'] == 'ImplicitCastExpr':
            cast = node.get('castKind')
            require(cast in ('LValueToRValue', 'ArrayToPointerDecay', 'FunctionToPointerDecay')
                    or (cast == 'IntegralCast' and dtype(node) in INDEX)
                    or (cast == 'IntegralToFloating' and dtype(node) == 'float'),
                    f'unsupported CUDA conversion: {cast}')
        node, = children(node, 1)
    return node


def statements(node):
    return children(node) if node['kind'] == 'CompoundStmt' else [node]


def declaration(stmt):
    require(stmt.get('kind') == 'DeclStmt', 'expected a single local declaration')
    var, = children(stmt, 1)
    require(var['kind'] == 'VarDecl' and var.get('name') and var['name'] not in BUILTINS,
            'invalid or shadowed CUDA variable')
    return var


def operator(node, op, kind='BinaryOperator'):
    require(node.get('kind') == kind and node.get('opcode') == op, f'expected {op} in CUDA kernel')
    return children(node, 2)


class Kernel:
    def __init__(self, source, arity):
        self.text, params, self.body = parse(source)
        require(len(params) == arity + 2, 'expected all input pointers, output pointer, then int length')
        self.env = {}
        self.names = {p['name'] for p in params}
        for i, p in enumerate(params[:-1]):
            ty = p['type']['qualType'].removesuffix('__restrict')
            require(ty == 'float *' or (i < arity and ty == 'const float *'),
                    'only float pointers; output must be writable')
            self.env[p['id']] = f'in{i}' if i < arity else 'out'
        require(dtype(params[-1]) in INDEX, 'length must be int or unsigned int')
        self.env[params[-1]['id']] = 'n'

    def role(self, node):
        node = strip(node)
        if node.get('kind') == 'DeclRefExpr':
            ref = node['referencedDecl']
            if ref['id'] in self.env:
                return self.env[ref['id']]
            if ref['name'] in BUILTINS:
                return ref['name']
        if node.get('kind') == 'MemberExpr' and node.get('name') == 'x' and not node.get('isArrow'):
            base, = children(node, 1)
            obj = self.role(base)
            if obj in ('blockIdx', 'blockDim', 'threadIdx'):
                return {'blockIdx': 'p', 'blockDim': 'block', 'threadIdx': 't'}[obj]
        raise Unsupported('expected a known local, parameter or .x launch coordinate')

    def literal(self, node):
        if node.get('kind') == 'IntegerLiteral' and dtype(node) in INDEX:
            return Fraction(int(node['value']))
        require(node.get('kind') == 'FloatingLiteral' and dtype(node) == 'float', 'use small literals with f suffix')
        loc = node['range']['begin']
        start = loc['offset']
        token = self.text[start:start + loc['tokLen']]
        require(re.fullmatch(r'(?:\d{1,8}(?:\.\d{0,12})?|\.\d{1,12})(?:[eE][+-]?\d{1,2})?[fF]', token),
                'use simple decimal float literals')
        return Fraction(token[:-1])

    def bind(self, var, value):
        require(var['name'] not in self.names and not var.get('storageClass') and not var.get('tls'), 'no shadowing or storage qualifiers')
        self.names.add(var['name'])
        self.env[var['id']] = value

    def address(self, node):
        node = strip(node)
        require(node['kind'] == 'ArraySubscriptExpr', 'use pointer[index]')
        ptr, idx = children(node, 2)
        return self.role(ptr), idx


class Pointwise(Kernel):
    guard = None

    def __init__(self, source, arity):
        super().__init__(source, arity)
        self.program = ir.Program(arity)

    def access(self, node):
        ptr, idx = self.address(node)
        require(isinstance(ptr, str) and (ptr == 'out' or ptr.startswith('in')), 'use a pointer parameter')
        buffer = self.program.inputs if ptr == 'out' else int(ptr[2:])
        return buffer, self.expr(idx), self.guard

    def expr(self, node):
        node = strip(node)
        kind = node.get('kind')
        if kind in ('DeclRefExpr', 'MemberExpr'):
            role = self.role(node)
            return {'p': ir.PID, 'block': ir.BLOCK, 't': ir.LANE}.get(role, role)
        if kind in ('IntegerLiteral', 'FloatingLiteral'):
            num = self.literal(node)
            require(num.denominator == 1 and 0 <= num <= 32767, 'use integer constants 0..32767')
            return Value('int', int(num), tensor=False)
        if kind == 'ArraySubscriptExpr':
            return self.program.load(*self.access(node))
        op = node.get('opcode')
        if kind == 'UnaryOperator' and op == '-':
            arg, = children(node, 1)
            require(dtype(node) in ('float', 'int'), 'no unsigned negation')
            return ir.negate(self.expr(arg), None)
        if kind == 'BinaryOperator' and op in ('+', '-', '*'):
            x, y = map(self.expr, children(node, 2))
            if isinstance(x, ir.Index) or isinstance(y, ir.Index):
                require(dtype(node) in INDEX, 'index arithmetic must be integral')
                return self.program.index(op, x, y)
            require(dtype(node) == 'float', 'unsupported index or integer arithmetic')
            return binary(op, x, y, None)
        raise Unsupported(f'unsupported CUDA expression: {kind}')

    def local(self, stmt):
        var = declaration(stmt)
        rhs, = children(var, 1)
        val = self.expr(rhs)
        if isinstance(val, Value):
            require(dtype(var) == 'float', 'use float for data temporaries')
        else:
            require(dtype(var) in INDEX and (isinstance(val, ir.Index) or val == 'n'),
                    'use int or unsigned for index temporaries')
        self.bind(var, val)

    def guarded_store(self, index, live):
        require(live, 'missing guarded output store')
        self.guard = ir.Guard(index)
        outer, names = self.env.copy(), self.names.copy()
        for stmt in live[:-1]:
            self.local(stmt)
        lhs, rhs = operator(live[-1], '=')
        address = self.access(lhs)
        value = self.expr(rhs)
        require(isinstance(value, Value), 'expected output arithmetic')
        self.program.store(*address, value)
        self.guard = None
        self.env, self.names = outer, names

    def lower(self):
        for pos, stmt in enumerate(self.body):
            if stmt['kind'] == 'DeclStmt':
                self.local(stmt)
                continue
            require(stmt['kind'] == 'IfStmt', 'guard each CUDA store with if (i < n)')
            cond, branch = children(stmt, 2)
            cond = strip(cond)
            require(cond.get('kind') == 'BinaryOperator', 'expected a simple index comparison')
            x, y = map(self.expr, children(cond, 2))
            guard = (x, cond.get('opcode'), y)
            index = y if x == 'n' else x
            require(isinstance(index, ir.Index), 'expected a lane index')
            then = statements(branch)
            if guard in ((index, '<', 'n'), ('n', '>', index)):
                self.guarded_store(index, then)
            else:
                require(guard in ((index, '>=', 'n'), ('n', '<=', index)) and len(then) == 1
                        and then[0]['kind'] == 'ReturnStmt' and not children(then[0]),
                        'guard must select exactly i < n')
                self.guarded_store(index, self.body[pos+1:])
                break
        return self.program


CONTRACT = ('Exact arithmetic, not IEEE; equal contiguous disjoint float arrays, inputs in order, '
            'fresh output then int N. 1 <= N <= 2147482624. CUDA grid=(ceil(N/block),1,1), '
            'blockDim=(block,1,1), one thread per element.')
PROMPT = '''Return only a single CUDA C++ __global__ void kernel, no includes, macros or launcher.
Use float pointers in input order, then float* out, int n. Use
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= n) return;
then optional fresh float temporaries and exactly one final out[i] = expression;
Use input[i], +, -, *, unary minus and small integers only. No function calls.'''
