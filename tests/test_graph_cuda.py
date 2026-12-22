"""Syntax-only CUDA parsing. No submitted source is generated into executable code."""
import shutil
import unittest
from unittest.mock import patch

from kernelproof.graph import Access, Graph, binary, input_at, literal, reduce_sum, unary
from kernelproof.graph_cuda import parse
from kernelproof.ir import Unsupported


SCANS = '''extern "C" __global__ void blend(const float* A, const float* B, float* out, int n) {
    const int row = blockIdx.x;
    if (threadIdx.x != 0) return;
    int base = n * row;
    float s = 0.0f, t = 0;
    for (int j=0; j<n; ++j) {
        const int i = j + base;
        const float v = A[i] - B[i];
        s += v*v;
        t += B[i];
        float unused = A[i];
    }
    const float m = t/n;
    out[row] = s - 3*m;
}'''

MAP = '''__global__ void transform(const float *data, float *dst, int width) {
    int lane = threadIdx.x;
    if (lane == 0) {
        int r = blockIdx.x;
        float sum = 0;
        for (int k=0; k<width; k++) sum += data[r*width+k];
        float mu = sum / width;
        float total = 0.f;
        for (int k=0; k<width; ++k) {
            float centered = data[r*width+k] - mu;
            total += centered * centered;
        }
        for (int k=0; k<width; ++k) {
            int pos = width*r + k;
            float scaled = -data[pos] * total;
            dst[pos] = scaled + mu;
        }
    }
}'''


class Screening(unittest.TestCase):
    def test_cuda_screen_runs_first(self):
        with patch('kernelproof.cuda.subprocess.run') as clang:
            for extra in ('#include <file>', '\\', '__asm__', '+' * 800, 'x' * 12001):
                with self.assertRaises(Unsupported):
                    parse(SCANS + extra)
            clang.assert_not_called()


@unittest.skipUnless(shutil.which('clang++'), 'requires Clang CUDA frontend')
class DirectScans(unittest.TestCase):
    def reject(self, source, changes):
        for orig, replacement in changes:
            with self.subTest(orig=orig, replacement=replacement):
                self.assertIn(orig, source)
                with self.assertRaises(Unsupported):
                    parse(source.replace(orig, replacement, 1))

    def test_unary_maps(self):
        code = SCANS.replace('v*v', 'fmaxf(fabsf(v) - 1.0f, 0.0f)')
        result = parse(code)
        summand = result.output.args[0].args[0]
        self.assertEqual(summand.op, 'relu')
        self.assertEqual(summand.args[0].args[0].op, 'abs')
        self.reject(code, [('1.0f, 0.0f', '1.0f, 1.0f'), ('fabsf(v)', 'fabsf(++v)')])

    def test_parallel_sums_and_unused_read(self):
        x, y = input_at(0), input_at(1)
        diff = binary('-', x, y)
        s = reduce_sum(binary('*', diff, diff))
        m = unary('divN', reduce_sum(y))
        output = binary('-', s, binary('*', literal(3), m))
        reads = tuple(Access(i, 'cell', 'live') for i in (0, 1, 1, 0))
        self.assertEqual(parse(SCANS), Graph('cuda', ('A', 'B'), output, reads, Access(2, 'row', 'owner')))
        self.assertNotEqual(parse(SCANS.replace('v*v', 'v+v')).output, output)

    def test_dependent_scans_and_final_broadcast(self):
        x = input_at(0)
        mu = unary('divN', reduce_sum(x))
        diff = binary('-', x, mu)
        total = reduce_sum(binary('*', diff, diff))
        output = binary('+', binary('*', unary('neg', x), total), mu)
        self.assertEqual(parse(MAP), Graph('cuda', ('data',), output,
                         (Access(0, 'cell', 'live'),) * 3, Access(1, 'cell', 'live')))

    def test_arity_slots_and_direct_map(self):
        params = ''.join(f'const float *v{i}, ' for i in range(8))
        source = f'''__global__ void f({params} float* Z, int N) {{
            if (threadIdx.x != 0) {{return;}}
            for(int col=0; col<N; ++col) {{
                int offset = blockIdx.x*N + col;
                Z[offset] = v7[offset] * (1.0f/N);
            }}
        }}'''
        self.assertEqual(parse(source).output, binary('*', input_at(7), unary('divN', literal(1))))
        self.reject(source, [('v0,', 'v0, const float *v8,'), ('1.0f/N', '1/N')])

    def test_no_loop_carried_dependencies_or_stale_copies(self):
        self.reject(SCANS, [
            ('s = 0.0f', 's = 1'), ('s = 0.0f', 's'), ('s = 0.0f', 's = s'),
            ('s += v*v;', 's += v*v + t;'), ('t += B[i];', 't += s * B[i];'),
            ('s += v*v;', 's += v*s;'), ('s += v*v;', 's += v; s += v*v;'),
            ('s += v*v;', 'float a = s; s += v*v + a;'),
            ('s += v*v;', 's += v*v; float captured = s;'),
            ('for (', 'float stale = s; for ('), ('s += v*v;', 'float q = 0; q += v*v;'),
            ('t += B[i];', 't = B[i];'), ('t += B[i];', 't -= B[i];'),
            ('const float m', 'for(int k=0;k<n;++k) s += A[base+k]; const float m'),
            ('const float m', 's = 0; const float m'), ('t/n', 't++ / n'),
            ('const float v', 'float s = 0; const float v'), ('s - 3*m', 'v - 3*m'),
            ('s += v*v;', 's += (t=0, v*v);'), ('s += v*v;', 's += v++;'),
        ])

    def test_owner_and_exact_scan_bounds(self):
        self.reject(SCANS, [
            ('if (threadIdx.x != 0) return;', ''), ('threadIdx.x', 'blockIdx.x'),
            ('threadIdx.x', 'threadIdx.y'), ('!= 0', '== 0'), ('!= 0', '!= 1'),
            ('return;', '{ out[row] = 0; return; }'), ('return;', 'return; else return;'),
            ('j=0', 'j=1'), ('int j', 'static int j'), ('int j', 'unsigned j'),
            ('j<n', 'j<=n'), ('j<n', 'j<blockDim.x'), ('j<n', ''), ('j<n', 'row<n'),
            ('++j', '++n'), ('++j', 'j+=2'), ('++j', ''), ('++j', '++j,++j'),
            ('int i =', 'int n = row; int i ='), ('s +=', 'if(j>2) s +='),
            ('t +=', 'j++; t +='), ('t +=', 'if (j) break; t +='),
        ])
        self.reject(MAP, [('lane == 0', 'lane == 1'), ('lane == 0', 'lane != 0'),
                          ('    }\n}', '    }\n    dst[0]=0;\n}')])

    def test_all_addresses_including_dead_reads_and_store_ownership(self):
        self.reject(SCANS, [
            ('blockIdx.x', 'blockIdx.y'), ('n * row', 'n * n'), ('n * row', 'n * threadIdx.x'),
            ('j + base', 'base'), ('j + base', 'base + j + 1'), ('A[i]', '*(A+i)'),
            ('A[i]', 'out[i]'), ('B[i]', 'B[j]'), ('unused = A[i]', 'unused = A[i+1]'),
            ('unused = A[i]', 'unused = out[i]'), ('float s', 'float leak = A[base]; float s'),
            ('t +=', 'out[i] = 0; t +='), ('out[row]', 'out[base]'), ('out[row]', 'out[0]'),
            ('out[row]', 'out[row] = 0; out[row]'), ('s - 3*m', '0'), ('s - 3*m', 's + A[row]'),
        ])
        self.reject(MAP, [
            ('dst[pos]', 'dst[r]'), ('dst[pos]', 'dst[k]'), ('dst[pos]', 'dst[pos] += 1; dst[pos]'),
            ('scaled + mu', 'mu'), ('data[pos]', 'data[r]'), ('data[pos]', 'dst[pos]'),
            ('int pos', 'total += data[r*width+k]; int pos'), ('int pos', '++k; int pos'),
        ])

    def test_types_effects_and_integer_arithmetic(self):
        self.reject(SCANS, [
            ('const float* A', 'float* A'), ('const float* A', 'const float A[]'),
            ('float* out', 'float* __restrict__ out'), ('int n', 'unsigned n'),
            ('int n)', 'int n) noexcept'), ('int base', 'short base'), ('int base', 'auto base'),
            ('float s', 'volatile float s'), ('float s', 'static float s'), ('float s', 'alignas(8) float s'),
            ('void blend', 'void static blend'), ('float s', 'thread_local float s'),
            ('int j', 'thread_local int j'), ('int i', 'thread_local int i'),
            ('float s', '__shared__ float buf[128]; float s'), ('float s', '__syncthreads(); float s'),
            ('v*v', 'rsqrtf(v)'), ('v*v', '(float)v*v'), ('v*v', 'v*(1/n)'), ('v*v', 'v*(2*3)'),
            ('t/n', 't/row'), ('t/n', 't/(float)n'), ('t/n', 't/2'), ('t/n', '1/n'),
            ('3*m', '0.5f*m'), ('3*m', '3.0*m'), ('3*m', '-1u*m'), ('3*m', '32768*m'),
            ('const float m', 'const float *alias = A; const float m'),
        ])
