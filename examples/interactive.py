"""Manual bridge to a chat model. Paste only model text, ending with a lone dot."""
from kernelproof import generate

REFERENCE = '''def blend(x, y, z):
    gap = torch.sub(x, y)
    return gap * gap + 3 * z
'''


def chat(messages):
    for m in messages:
        print(m['role'], m['content'])
    print('Paste response; finish with a single . line')
    return '\n'.join(iter(input, '.'))


if __name__ == '__main__':
    run = generate(REFERENCE, provider=chat)
    print(run.reason, [step.result.status for step in run.trace])
    print(run.kernel)
