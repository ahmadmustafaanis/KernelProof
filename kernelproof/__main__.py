"""Offline file interface to check(). No imports of submitted source or model calls."""
import argparse
import json
import os
from pathlib import Path
import stat
import tempfile

from . import Observation, check

EXIT = {'proved': 0, 'disproved': 1, 'unsupported': 2, 'inconclusive': 3, 'error': 4}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def arguments(argv):
    parser = Parser(prog='kernelproof', description='Check kernel source and emit a JSON verdict.')
    sub = parser.add_subparsers(required=True)
    cmd = sub.add_parser('check', allow_abbrev=False, help='compare source files without executing them')
    cmd.add_argument('reference', type=Path, help='PyTorch reference source')
    cmd.add_argument('kernel', type=Path, help='kernel source, without imports or launcher')
    cmd.add_argument('--backend', choices=('triton', 'cuda'), default='triton')
    cmd.add_argument('--block', type=int, default=128, help='tile size (default 128)')
    cmd.add_argument('--width', type=int, help='specialize supported row checks to this width')
    cmd.add_argument('--items-per-lane', type=int, default=1, help='pointwise outputs per lane (1–4)')
    cmd.add_argument('--dtype', choices=('float16', 'float32', 'float64', 'off'), default='float32')
    cmd.add_argument('--atol', type=float, default=1e-6)
    cmd.add_argument('--rtol', type=float, default=1e-5)
    cmd.add_argument('--observations', type=Path, help='JSON array of output captures instead of IR probes')
    cmd.add_argument('--proof', type=Path, help='save a verified Lean certificate to a new file')
    return parser.parse_args(argv)


def source(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f'expected a regular file: {path}')
    # One character beyond the public API limit: oversized input must be
    # rejected, never silently truncated into a different valid program.
    with path.open(encoding='utf8', newline='') as stream:
        return stream.read(12001)


def captures(path):
    if path is None:
        return None
    if not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size > 4_000_000:
        raise ValueError('observations must be a regular JSON file up to 4 MB')
    try:
        data = json.loads(path.read_text(encoding='utf8'))
        if type(data) is not list:
            raise ValueError('expected a JSON array of observations')
        return [Observation(**item) for item in data]
    except (TypeError, RecursionError) as exc:
        raise ValueError('malformed observations') from exc


def export(path, proof):
    # Publish only a complete certificate; an existing path or symlink wins.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent) as tmp:
        tmp.write(proof)
        tmp.flush()
        os.link(tmp.name, path)


def main(argv=None):
    try:
        args = arguments(argv)
        result = check(source(args.reference), source(args.kernel), backend=args.backend,
                       block=args.block, width=args.width, items_per_lane=args.items_per_lane,
                       dtype=None if args.dtype == 'off' else args.dtype, atol=args.atol, rtol=args.rtol,
                       observations=captures(args.observations))
        proof_path = None
        if result.verified and args.proof is not None:
            export(args.proof, result.proof)
            proof_path = str(args.proof)
        reply = dict(status=result.status, verified=result.verified, message=result.message,
                     backend=args.backend, block=result.block, width=args.width,
                     items_per_lane=result.items_per_lane, assumptions=result.assumptions,
                     witness=result.witness, proof_path=proof_path,
                     levels={key: level.as_dict() for key, level in result.levels.items()})
    except (OSError, ValueError) as exc:
        reply = dict(status='error', verified=False, message=str(exc), proof_path=None)
    print(json.dumps(reply, allow_nan=False))
    return EXIT[reply['status']]


if __name__ == '__main__':
    raise SystemExit(main())
