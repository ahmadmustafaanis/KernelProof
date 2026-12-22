"""Per-property evidence. No numerical observation can produce a Lean verdict."""
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Level:
    name: str
    status: str
    evidence: str
    detail: str
    metrics: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


def static_levels(status, lowered, layout_proved):
    proved = status == 'proved'
    unknown = 'unknown' if status == 'inconclusive' else 'not_checked'
    structure = 'checked' if lowered else 'unsupported' if status == 'unsupported' else unknown
    geometry = 'proved' if proved or layout_proved else unknown
    lean = 'lean' if geometry == 'proved' else 'none'
    math = {'proved': 'lean', 'disproved': 'exact_witness'}.get(status, 'none')
    return {
        'L1': Level('Shape and layout', structure, 'frontend' if lowered else 'none',
                    'Compatible under the declared contract; actual buffers are caller assumptions.'
                    if lowered else 'No complete shape and layout check.'),
        'L2': Level('Memory safety', geometry, lean,
                    'Modeled index bounds and active accesses (safety).' if lean == 'lean'
                    else 'No accepted Lean bounds proof.'),
        'L3': Level('Parallel correctness', geometry, lean,
                    'Unique coverage and output ownership in the model, not general race freedom.'
                    if lean == 'lean' else 'No accepted Lean ownership proof.'),
        'L4': Level('Mathematical equivalence', status, math,
                    {'proved': 'All modeled values agree under the exact contract.',
                     'disproved': 'Exact outputs differ; see witness.',
                     'unsupported': 'Outside the admitted source or proof fragment.',
                     'inconclusive': 'No accepted proof or counterexample.'}[status]),
        'L5': Level('Bitwise equivalence', 'not_checked', 'none', 'No floating-point comparison.'),
        'L6': Level('Numerical accuracy', 'not_checked', 'none', 'No tolerance comparison.'),
        'L7': Level('Numerical stability', 'not_checked', 'none', 'No stress observations.'),
        'L8': Level('Determinism', 'not_checked', 'none', 'No repeated runs on identical inputs.'),
    }


def format_summary(result):
    lines = [f'Exact verdict: {result.status}', result.assumptions]
    for key, level in result.levels.items():
        tag = '' if level.evidence == 'none' else f' [{level.evidence}]'
        lines.append(f'{key} {level.name}: {level.status}{tag} — {level.detail}')
    return '\n'.join(lines)
