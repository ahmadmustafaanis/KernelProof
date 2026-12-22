"""Emit standalone, independently replayable proofs for the GPU test matrix."""
from pathlib import Path
import argparse
from kernelproof import check
from .advanced import CASES as advanced
from .rows import CASES as rows


def emit(directory, backend='triton'):
    # Use the same compile-time tile sizes as the two numerical runners.
    directory.mkdir(parents=True, exist_ok=False)
    if backend == 'cuda':
        from .cuda import CASES
        from .serial import RMS
        cases = CASES | {'rms_serial': (CASES['rms'][0], RMS)}
    else:
        cases = rows | advanced
    for name, pair in cases.items():
        block = 128 if backend == 'cuda' or name in rows else (64 if name in ('RoPE', 'SwiGLU', 'LayerNorm') else 32)
        result = check(*pair, backend=backend, block=block, width=128 if name == 'full' else None)
        if not result.verified:
            raise SystemExit(f'{name}: {result.status}: {result.message}')
        path = directory / (name.replace(' ', '_') + '.lean')
        path.write_text(result.proof, encoding='utf8')
        print(path, result.assumptions)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path, help='new directory for Lean certificates')
    cli.add_argument('--backend', choices=('cuda', 'triton'), default='triton')
    args = cli.parse_args()
    emit(args.directory, args.backend)
