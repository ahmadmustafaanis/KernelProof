"""Lean certificates for a single shared-memory halving tree per row."""
from pathlib import Path

from . import rows
from .frontend import require


def certificate(ref: rows.Row, kernel: rows.Row, block: int, width: int | None) -> str:
    require(type(block) is int and block in (32, 64, 128, 256, 512, 1024), 'invalid CUDA block size')
    require(width is None or (type(width) is int and 1 <= width <= block), 'width must be in 1..block')
    require(kernel.masked or width == block, 'unmasked loads require width == block')
    # Run all the row equivalence gates before specializing the proof. Keep
    # the same global memory, load, normalization and store definitions.
    source = rows.certificate(ref, kernel, block, width)
    tree = Path(__file__).with_name('cuda_tree.lean.in').read_text(encoding='utf8')
    tree = tree.replace('@B@', str(block)).replace('@DEPTH@', str(block.bit_length() - 1))
    tree, scalar = tree.split('@SCALAR@')
    if not ref.rms:
        # The row theorem gives block uniqueness. Strengthen it to identify
        # the unique (block, thread) pair under the lane-zero store guard.
        scalar = scalar.replace('@WIDTH@', f'(_width : n = {width})' if width else '')
        scalar = scalar.replace('@ARG@', '_width' if width else '')
        require(source.count('theorem correct ') == source.count('#print axioms safety') == 1,
                'unexpected row correctness template')
        source = source.replace('theorem correct ', 'theorem rowCorrect ')
        source = source.replace('#print axioms safety', scalar + '#print axioms safety')
    head, _, tail = source.partition('def tileSum ')
    _, addr, tail = tail.partition('def addr ')
    require(addr and head.count('def rowSum ') == 1, 'unexpected row proof template')
    head = head.replace(' versus a full tile, accumulated in reverse order', '')
    source = head + tree + '\n' + addr + tail
    # Include the shared invariant in the same audited theorem as global safety.
    head, marker, tail = source.partition('theorem safety ')
    statement, proof, tail = tail.partition(':= by\n')
    params, colon, goal = statement.rpartition(' :\n')
    require(marker and proof and colon and 'addr n p j' in goal, 'unexpected row safety lemma')
    shared = f'    (0 < {block} ∧ stagesSafe {block} ({block}/2)) ∧\n'
    return head + marker + params + colon + shared + goal + proof + '  refine ⟨treeSafety, ?_⟩\n' + tail
