"""Extract static fixtures without importing CUDA dependencies."""
from kernelproof import check
from .sources import read_functions

functions = read_functions('rows_gpu.py')
CASES = {op: (functions[op], functions[op + '_kernel']) for op in ('fused', 'row_sum', 'row_mean', 'squares', 'rms')}
CASES['full'] = (functions['rms'], functions['full_kernel'])

if __name__ == '__main__':
    for op, pair in CASES.items():
        result = check(*pair, width=128 if op == 'full' else None)
        print(op, result.status, result.message)

    from kernelproof import generate
    ref, correct = CASES['rms']
    answers = iter([correct.replace('/ N', '/ BLOCK'), correct])
    run = generate(ref, provider=lambda messages: next(answers))
    for step in run.trace:
        print('RMSNorm repair:', step.result.status, step.result.witness or step.result.message)
