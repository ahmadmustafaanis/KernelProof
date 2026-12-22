from kernelproof import check

REFERENCE = '''def difference(x, y):
    return torch.mul(x + y, x - y)
'''
KERNEL = '''@triton.jit
def difference_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    a = tl.load(X + offsets, mask=mask, other=0)
    b = tl.load(Y + offsets, mask=mask, other=0)
    tl.store(Out + offsets, a * a - b * b, mask=mask)
'''
WRONG = KERNEL.replace('a * a -', 'a * a +')

if __name__ == '__main__':
    for src in (WRONG, KERNEL.replace('offsets < N', 'offsets <= N'), KERNEL):
        print(check(REFERENCE, src))
