"""Coverage probes: python3 -m examples.advanced. No GPU packages required."""
from kernelproof import check
from .sources import read_functions

src = read_functions('advanced_gpu.py')
CASES = {
    'RoPE': (src['rope'], src['rope_kernel']),
    'SwiGLU': (src['swiglu'], src['swiglu_kernel']),
    'LayerNorm': (src['layernorm'], src['layernorm_kernel']),
    'Tiled matmul': (src['mm'], src['mm_kernel']),
    'Online softmax': (src['softmax'], src['softmax_kernel']),
    'FlashAttention': (src['attention'], src['flash_kernel']),
    'Distributed attention': (
        src['distributed_attention'] + src['attention'],
        src['flash_kernel'] + src['partial_flash'] + src['distributed_flash'],
    ),
}

if __name__ == '__main__':
    print(f'{"Example":22} {"Status":13} Checker diagnostic')
    for name, (reference, kernel) in CASES.items():
        result = check(reference, kernel)
        print(f'{name:22} {result.status:13} {result.message.split(";")[0]}')
