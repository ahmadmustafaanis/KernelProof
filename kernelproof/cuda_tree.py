"""CUDA scratch schedule adapters for the shared row certificate builder."""
from dataclasses import replace
from pathlib import Path

from . import rows
from .ir import Schedule, require


def parts(order, block, scalar):
    def read(name):
        return Path(__file__).with_name(name + '.lean.in').read_text(encoding='utf8')

    logical = order == Schedule.SERIAL_N
    tree = order == Schedule.TREE
    require(tree or order in (Schedule.SERIAL_N, Schedule.SERIAL_BLOCK), 'unknown scratch schedule')
    fold = read('cuda_tree' if tree else 'cuda_serial') + '\n' + read('cuda_padding')
    if tree:
        fold = fold.replace('@SIZE@', '(size : b = 2^@DEPTH@ := by decide)')
        fold = fold.replace('@FOLD_EQ@', 'rw [size] at h ⊢\n  exact (treeSum _ @DEPTH@).trans (padded _ h)')
        shared = '(0 < @B@ ∧ stagesSafe @B@ (@B@/2))'
        safety = 'treeSafety'
    else:
        fold = fold.replace('@SIZE@', '').replace('@FOLD_EQ@', 'exact (serialSum _ b).trans (padded _ h)')
        shared = 'foldSafe @B@ @SPAN@'
        safety = 'serialSafety n _shape'
    return dict(FOLD=fold, SHARED=f'    {shared} ∧\n', CHECK=f'  refine ⟨{safety}, ?_⟩\n',
                WRITER=read('cuda_scalar') if scalar else '', ROW_NAME='rowCorrect',
                SPAN='n' if logical else '@B@', LE='(by have := shape.1; omega)' if logical else 'shape.2',
                DEPTH=str(block.bit_length()-1))


def certificate(ref: rows.Row, kernel: rows.Row, block: int, width: int | None) -> str:
    # Low-level callers may specify just the operation to instantiate a tree.
    if kernel.schedule == Schedule.LOGICAL:
        kernel = replace(kernel, schedule=Schedule.TREE)
    require(kernel.schedule in (Schedule.TREE, Schedule.SERIAL_N, Schedule.SERIAL_BLOCK),
            'expected a CUDA scratch schedule')
    return rows.certificate(ref, kernel, block, width)
