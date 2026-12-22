"""Run the repair path offline and replay an actual model proposal as inert text."""
from kernelproof import generate
from .demo import REFERENCE, WRONG, KERNEL
from .interactive import REFERENCE as BLEND

# Response to examples.interactive's prompt from a fresh Lor model session.
PROPOSAL = '''@triton.jit
def kernel(X, Y, Z, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    a = tl.load(X + i, mask=mask, other=0)
    b = tl.load(Y + i, mask=mask, other=0)
    c = tl.load(Z + i, mask=mask, other=0)
    gap = a - b
    tl.store(Out + i, gap * gap + 3 * c, mask=mask)'''


def replay(reference, *proposals):
    answers = iter(proposals)
    run = generate(reference, provider=lambda _: next(answers), max_attempts=len(proposals))
    for i, step in enumerate(run.trace, 1):
        print(i, step.result.status, step.result.witness or step.result.message)
    if run.kernel is None:
        raise SystemExit(run.reason)
    print(run.kernel)


if __name__ == '__main__':
    print('Scripted repair:')
    replay(REFERENCE, WRONG, KERNEL)
    print('Recorded model proposal:')
    replay(BLEND, PROPOSAL)
