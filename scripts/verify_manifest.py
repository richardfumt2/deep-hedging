"""Check project file hashes; --write replaces the manifest after intentional edits."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'SHA256MANIFEST.json'
EXCLUDED_DIRS = {
    '.git',
    '.venv',
    '__pycache__',
    '.pytest_cache',
    'data',
    'reproduction',
    '.ipynb_checkpoints'
}
EXCLUDED_DIRS.update({'build', 'dist', 'venv', '.ruff_cache', '.mypy_cache'})
EXCLUDED_SUFFIXES = {'.pyc', '.aux', '.out', '.bbl', '.blg'}


def files():
    for path in sorted(ROOT.rglob('*')):
        relative = path.relative_to(ROOT)
        if not path.is_file() or path == MANIFEST:
            continue
        if any((part in EXCLUDED_DIRS or part.endswith('.egg-info') for part in relative.parts)):
            continue
        if path.suffix in EXCLUDED_SUFFIXES or (path.parent.name == 'paper' and path.suffix == '.log'):
            continue
        yield (relative.as_posix(), path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--write',
        action='store_true',
        help='Create a new manifest for intentional changes'
    )
    args = parser.parse_args()
    if args.write:
        records = {name: {'sha256': digest(path), 'bytes': path.stat().st_size} for name, path in files()}
        MANIFEST.write_text(json.dumps({'algorithm': 'SHA-256', 'files': records}, indent=2) + '\n')
        print(f'Wrote manifest for {len(records)} files.')
        return
    if not MANIFEST.exists():
        parser.exit(2, 'Missing SHA256MANIFEST.json\n')
    data = json.loads(MANIFEST.read_text())
    errors = []
    for name, expected in data['files'].items():
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT.resolve()):
            errors.append(f'Unsafe path: {name}')
        elif not path.is_file():
            errors.append(f'Missing: {name}')
        elif path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            errors.append(f'Modified: {name}')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(f"PASS: all {len(data['files'])} recorded files match their SHA-256 checksums.")
if __name__ == '__main__':
    main()
