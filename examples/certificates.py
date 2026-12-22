"""Emit standalone, independently replayable proofs for the GPU test matrix."""
from pathlib import Path
import argparse
from kernelproof import check
from .advanced import CASES as advanced
from .rows import CASES as rows


def emit(directory):
    # Use the same compile-time tile sizes as the two numerical runners.
    directory.mkdir(parents=True, exist_ok=False)
    for name, pair in (rows | advanced).items():
        block = 128 if name in rows else (64 if name in ('RoPE', 'SwiGLU', 'LayerNorm') else 32)
        result = check(*pair, block=block, width=128 if name == 'full' else None)
        if not result.verified:
            raise SystemExit(f'{name}: {result.status}: {result.message}')
        path = directory / (name.replace(' ', '_') + '.lean')
        path.write_text(result.proof, encoding='utf8')
        print(path, result.assumptions)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path, help='new directory for Lean certificates')
    emit(cli.parse_args().directory)
