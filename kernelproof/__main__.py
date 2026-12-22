"""Offline file interface to check(). No imports of submitted source or model calls."""
import argparse
import json
import os
from pathlib import Path
import stat
import tempfile

from . import check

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
    cmd.add_argument('--proof', type=Path, help='save a verified Lean certificate to a new file')
    return parser.parse_args(argv)


def source(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f'expected a regular file: {path}')
    # One character beyond the public API limit: oversized input must be
    # rejected, never silently truncated into a different valid program.
    with path.open(encoding='utf8', newline='') as stream:
        return stream.read(12001)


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
                       block=args.block, width=args.width, items_per_lane=args.items_per_lane)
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
