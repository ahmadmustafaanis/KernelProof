"""Extract reviewed fixed examples for static verification only. No compiler driver or GPU."""
from pathlib import Path
from kernelproof import check, generate
from .rows import CASES as triton


def kernels():
    text = Path(__file__).with_name('cuda_fixed.cu').read_text().split('// HOST')[0]
    return {fn.split('void ')[1].split('(')[0]: fn for fn in text.strip().split('\n\n')}


SOURCES = kernels()
REFERENCE = triton['fused'][0]
CASES = {name: (triton['squares' if name == 'row_squares' else name][0], SOURCES[name])
         for name in ('fused', 'row_sum', 'row_mean', 'row_squares', 'rms')}
if __name__ == '__main__':
    for name, pair in CASES.items():
        result = check(*pair, backend='cuda')
        print(name, result.status, result.message)
    replies = iter([SOURCES['fused_wrong'], SOURCES['fused']])
    run = generate(REFERENCE, provider=lambda _: next(replies), backend='cuda')
    for attempt in run.trace:
        print(attempt.result.status, attempt.result.witness or attempt.result.message)
    print(run.kernel)
