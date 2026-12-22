"""One CUDA block per contiguous row, with an explicit synchronizing tree."""
from dataclasses import dataclass
from fractions import Fraction

from . import ir
from .cuda import Kernel, INDEX, children, declaration, dtype, operator, statements, strip
from .frontend import Unsupported, require
from .rows import Reduction, Row


@dataclass(frozen=True)
class Shift:
    reduction: Reduction
    eps: Fraction


@dataclass(frozen=True)
class Factors:
    parts: tuple


# Each role tracks one particular value; no implicit fallback for unmatched ops.
RULES = {
    ('*', 'p', 'n'): 'base', ('+', 'base', 't'): 'i',
    ('+', 't', 's'): 'partner', ('*', 'x', 'x'): 'square',
    ('<', 't', 'n'): 'valid', ('>', 'n', 't'): 'valid',
    ('==', 't', 0): 'first', ('==', 0, 't'): 'first',
    ('<', 't', 's'): 'active', ('>', 's', 't'): 'active',
    ('>', 's', 0): 'more', ('<', 0, 's'): 'more',
    ('/', 'block', 2): 'half', ('>>', 'block', 1): 'half',
}


class RowKernel(Kernel):
    def __init__(self, src, arity, block, width):
        super().__init__(src, arity)
        self.block = block
        self.full = width == block
        self.reduction = None  # scratch[0] isn't a result until the final barrier
        self.inside = False
        self.scratch = False
        self.unmasked = False

    def slot(self, node):
        ptr, index = self.address(node)
        return ptr, self.expr(index)

    def expr(self, node):
        node = strip(node)
        kind = node.get('kind')
        if kind in ('DeclRefExpr', 'MemberExpr'):
            return self.role(node)
        if kind in ('IntegerLiteral', 'FloatingLiteral'):
            return self.literal(node)
        if kind == 'ConditionalOperator':
            guard, load, pad = children(node, 3)
            require(self.expr(guard) == 'valid' and self.slot(load) == ('in0', 'i')
                    and self.expr(pad) == 0 and dtype(node) == 'float',
                    'load only t < n ? x[row*n+t] : 0.0f')
            return 'x'
        if kind == 'ArraySubscriptExpr':
            ptr, idx = self.slot(node)
            if (ptr, idx) == ('scratch', 0) and self.reduction is not None:
                return self.reduction
            if self.inside or self.full:
                if (ptr, idx) in (('in0', 'i'), ('in1', 't')) and not self.inside:
                    self.unmasked = True
                if (ptr, idx) == ('in0', 'i'):
                    return 'x'
                if (ptr, idx) == ('in1', 't'):
                    return 'w'
            raise Unsupported('unexpected access, missing tail guard or premature scratch read')
        if kind == 'CallExpr':
            fn, arg = children(node, 2)
            shifted = self.expr(arg)
            require(self.role(fn) == 'rsqrtf' and isinstance(shifted, Shift),
                    'use rsqrtf(buf[0] / n + epsilon) after reduction')
            return Factors((shifted,))
        if kind == 'BinaryOperator':
            x, y = map(self.expr, children(node, 2))
            op = node.get('opcode')
            role = RULES.get((op, x, y))
            if not role and op in ('+', '*'):
                role = RULES.get((op, y, x))
            if role:
                return role
            if op == '/' and isinstance(x, Reduction) and x.divisor is None:
                if isinstance(y, Fraction) and y.denominator == 1 and 1 <= y <= 32767:
                    return Reduction(x.square, int(y))
                require(y in ('n', 'block'), 'use the logical length as the divisor')
                return Reduction(x.square, 'N' if y == 'n' else 'BLOCK')
            if op == '+' and isinstance(x, Reduction) and isinstance(y, Fraction):
                require(0 < y <= 32767 and y.denominator <= 10**12, 'use a positive decimal epsilon')
                return Shift(x, y)
            if op == '*':
                def factors(value):
                    require(isinstance(value, Factors) or value in ('x', 'w'), 'invalid normalization factor')
                    return value.parts if isinstance(value, Factors) else (value,)
                parts = factors(x) + factors(y)
                require(len(parts) <= 3, 'too many factors')
                return Factors(parts)
        raise Unsupported(f'unsupported CUDA row expression: {kind} {node.get("opcode", "")}')

    def local(self, stmt):
        var = declaration(stmt)
        rhs, = children(var, 1)
        if rhs.get('kind') == 'CUDASharedAttr':
            require(not self.scratch and self.reduction is None and var['name'] not in self.names
                    and var['type']['qualType'] == f'float[{self.block}]' and var.get('storageClass') == 'static',
                    f'declare one __shared__ float scratch[{self.block}]')
            self.env[var['id']] = 'scratch'
            self.names.add(var['name'])
            self.scratch = True
            return
        role = self.expr(rhs)
        if role in ('p', 't', 'base', 'i', 'block', 'n'):
            require(dtype(var) in INDEX, 'expected integer offset')
        elif role in ('valid', 'first'):
            require(dtype(var) == 'bool', 'expected bool guard')
        else:
            require(dtype(var) == 'float' and (role in ('x', 'w', 'square')
                    or isinstance(role, (Reduction, Shift, Factors, Fraction))), 'expected float data')
        self.bind(var, role)

    def barrier(self, stmt):
        require(stmt.get('kind') == 'CallExpr' and self.role(children(stmt, 1)[0]) == '__syncthreads',
                'all threads must reach __syncthreads() here')
        return ir.Barrier()

    def scratch_slot(self, node):
        ptr, index = self.slot(node)
        require(ptr == 'scratch', 'expected access to shared scratch')
        return index

    def loop(self, stmt):
        require(stmt.get('kind') == 'ForStmt', 'expected a uniform halving loop')
        init, placeholder, cond, inc, body = children(stmt, 5)
        stride = declaration(init)
        rhs, = children(stride, 1)
        require(not placeholder and dtype(stride) in INDEX, 'expected an integral stride')
        start = self.expr(rhs)
        self.bind(stride, 's')
        condition = self.expr(cond)
        op = inc.get('opcode')
        require(op in ('>>=', '/='), 'halve stride with >>= 1 or /= 2')
        target, amount = operator(inc, op, 'CompoundAssignOperator')
        require(self.role(target) == 's' and self.expr(amount) == (1 if op == '>>=' else 2),
                'halve the loop induction variable')
        require(body.get('kind') == 'CompoundStmt', 'loop must contain a conditional update and a barrier')
        guard, sync = children(body, 2)
        require(guard.get('kind') == 'IfStmt', 'only the lower half may write')
        owner, branch = children(guard, 2)
        owner = self.expr(owner)
        updates = statements(branch)
        require(len(updates) == 1, 'one update per active thread')
        update = updates[0]
        if update.get('opcode') == '+=':
            lhs, partner = operator(update, '+=', 'CompoundAssignOperator')
            own = lhs
        else:
            lhs, add = operator(update, '=')
            own, partner = operator(strip(add), '+')
        stage = ir.Halve(start, condition, 2, owner, self.scratch_slot(lhs),
                         (self.scratch_slot(own), self.scratch_slot(partner)), self.barrier(sync))
        del self.env[stride['id']]
        return stage

    def serial(self, stmt):
        guard, body = children(stmt, 2)
        owner = self.expr(guard)
        require(body.get('kind') == 'CompoundStmt', 'expected a single-owner reduction body')
        decl, loop, publish = children(body, 3)
        acc = declaration(decl)
        require(dtype(acc) == 'float', 'use a float accumulator')
        initial = self.expr(children(acc, 1)[0])
        self.bind(acc, 'acc')
        require(loop.get('kind') == 'ForStmt', 'expected a serial scratch fold')
        init, placeholder, cond, inc, step = children(loop, 5)
        counter = declaration(init)
        require(not placeholder and dtype(counter) in INDEX, 'use an integral induction variable')
        start = self.expr(children(counter, 1)[0])
        self.bind(counter, 'j')
        lhs, rhs = operator(strip(cond), '<')
        require(self.role(lhs) == 'j', 'expected j < n or j < blockDim.x')
        upper = self.expr(rhs)
        if inc.get('kind') == 'UnaryOperator' and inc.get('opcode') == '++':
            target, = children(inc, 1)
            delta = 1
        else:
            target, amount = operator(inc, '+=', 'CompoundAssignOperator')
            delta = self.expr(amount)
        require(self.role(target) == 'j', 'increment the induction variable')
        updates = statements(step)
        require(len(updates) == 1, 'expected one accumulation per iteration')
        update = updates[0]
        if update.get('opcode') == '+=':
            dest, item = operator(update, '+=', 'CompoundAssignOperator')
        else:
            dest, value = operator(update, '=')
            previous, item = operator(strip(value), '+')
            require(self.role(previous) == 'acc', 'accumulate the previous sum')
        require(self.role(dest) == 'acc', 'write only the local accumulator')
        read = self.scratch_slot(item)
        del self.env[counter['id']]
        dst, value = operator(publish, '=')
        require(self.role(value) == 'acc', 'publish the final accumulator')
        slot = self.scratch_slot(dst)
        del self.env[acc['id']]
        return ir.Fold(owner, start, upper, delta, initial, read, slot)

    def lower(self):
        pos = next((i for i, stmt in enumerate(self.body) if stmt['kind'] != 'DeclStmt'), None)
        require(pos is not None and len(self.body) >= pos + 4, 'expected scratch initialization, barrier, loop, store')
        for stmt in self.body[:pos]:
            self.local(stmt)
        init, sync, loop = self.body[pos:pos+3]
        lhs, rhs = operator(init, '=')
        slot, data = self.scratch_slot(lhs), self.expr(rhs)
        require(data in ('x', 'square'), 'reduce the masked input or its square')
        x = ir.Value('input', 0)
        element = x if data == 'x' else ir.binary('*', x, x, None)
        effects = [ir.Fill(slot, element), self.barrier(sync)]
        after = pos + 3
        if loop.get('kind') == 'IfStmt':
            effects.extend((self.serial(loop), self.barrier(self.body[after])))
            after += 1
        else:
            effects.append(self.loop(loop))
        effects.append(ir.Consume(0))
        self.reduction, schedule = ir.execute_scratch(effects, self.block)
        for stmt in self.body[after:-1]:
            self.local(stmt)
        end = self.body[-1]
        require(end.get('kind') == 'IfStmt', 'guard the final store with t == 0 or t < n')
        guard, branch = children(end, 2)
        mask = self.expr(guard)
        require(mask in ('first', 'valid'), 'incorrect output guard')
        self.inside = mask == 'valid'
        body = statements(branch)
        require(body, 'missing output store')
        for stmt in body[:-1]:
            self.local(stmt)
        dest, value = operator(body[-1], '=')
        role = self.expr(value)
        if mask == 'first':
            require(self.slot(dest) == ('out', 'p') and isinstance(role, Reduction),
                    'one scalar per block: out[blockIdx.x] = scratch[0] with optional / n')
            return Row(role, masked=not self.unmasked, schedule=schedule)
        require(self.slot(dest) == ('out', 'i') and isinstance(role, Factors),
                'RMSNorm output must be stored to out[row*n+t]')
        parts = role.parts
        factors = [part for part in parts if isinstance(part, Shift)]
        require(len(factors) == 1 and parts.count('x') == 1 and parts.count('w') <= 1,
                'expected x * rsqrtf(mean_square + eps) and optional w[t]')
        return Row(factors[0].reduction, factors[0].eps, 'w' in parts, masked=not self.unmasked, schedule=schedule)


def prompt(ref, block):
    return f'''Write one raw CUDA C++ __global__ void kernel. No headers, macros, launcher or markdown.
Use const float* x, optional const float* w only for weighted RMSNorm, float* out, int n.
One block per row, exactly {block} threads. Use this body with fresh names:
__shared__ float buf[{block}];
int t = threadIdx.x;
int i = blockIdx.x*n + t;
float a = t < n ? x[i] : 0.0f;
buf[t] = {"a*a" if ref.reduction.square else "a"};
__syncthreads();
for (int s = blockDim.x/2; s > 0; s >>= 1) {{
    if (t < s) buf[t] += buf[t+s];
    __syncthreads();
}}
Instead of the halving loop you may use a single-owner fold and another barrier:
if (t == 0) {{ float total = 0.0f; for (int j=0; j<n; ++j) total += buf[j]; buf[0] = total; }}
__syncthreads();
End with if (t == 0) out[blockIdx.x] = buf[0]; for sum or use buf[0] / n for mean.
For RMSNorm instead use if (t < n) out[i] = a * rsqrtf(buf[0] / n + 1e-5f) * w[t];
Match epsilon from the reference (f suffix); omit the w[t] factor for unweighted RMSNorm.'''
