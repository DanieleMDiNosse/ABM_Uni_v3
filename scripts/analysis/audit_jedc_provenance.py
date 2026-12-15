"""Freeze the submitted JEDC evidence; never launch simulations or renderers.

This deliberately bounded TeX reader supports literal floats/longtables, comments,
iftrue/iffalse and else. Includes and other conditionals fail closed: expanding
arbitrary TeX macros would require a different inventory strategy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

STATUSES = {'graphics_only', 'partial_reconstruction', 'unresolved'}
FILE_FIELDS = ('numerical', 'generators', 'configs', 'evidence')


def active_tex(text: str) -> str:
    """Blank inactive text while preserving line numbers and escaped percent signs."""
    lines = []
    for line in text.splitlines(keepends=True):
        for i, char in enumerate(line):
            if char == '%' and (i - len(line[:i].rstrip('\\'))) % 2 == 0:
                line = line[:i] + ''.join('\n' if c == '\n' else ' ' for c in line[i:])
                break
        lines.append(line)
    text = ''.join(lines)
    text = re.sub(r'\\begin\{comment\}.*?\\end\{comment\}',
                  lambda m: ''.join('\n' if c == '\n' else ' ' for c in m[0]), text, flags=re.S)
    stack = []
    enabled = True
    pos = 0
    result = []
    for token in re.finditer(r'\\(?:if[a-zA-Z]*|else|fi)\b', text):
        part = text[pos:token.start()]
        result.append(part if enabled else ''.join('\n' if c == '\n' else ' ' for c in part))
        word = token[0][1:]
        if word in ('iftrue', 'iffalse'):
            stack.append((enabled, word == 'iftrue', False))
            enabled = enabled and word == 'iftrue'
        elif word == 'else' and stack:
            parent, condition, seen_else = stack[-1]
            if seen_else:
                raise ValueError('Duplicate TeX else')
            stack[-1] = (parent, condition, True)
            enabled = parent and not condition
        elif word == 'fi' and stack:
            enabled = stack.pop()[0]
        else:
            raise ValueError(f'Unsupported or unmatched TeX conditional: {word}')
        result.append(' ' * len(token[0]))
        pos = token.end()
    if stack:
        raise ValueError('Unterminated TeX conditional')
    part = text[pos:]
    result.append(part if enabled else ''.join('\n' if c == '\n' else ' ' for c in part))
    active = ''.join(result)
    if re.search(r'\\(?:input|include)\s*\{', active):
        raise ValueError('TeX includes require an explicit recursive inventory')
    return active


def inventory_tex(text: str) -> list[dict]:
    """Enumerate numbered objects, not individual subfigure panels."""
    active = active_tex(text)
    objects = []
    opened = None
    for match in re.finditer(r'\\(begin|end)\{(figure\*?|table\*?|longtable)\}', active):
        action, env = match.groups()
        if action == 'begin':
            if opened is not None:
                raise ValueError('Nested numbered float')
            opened = (env, match.start())
        else:
            if opened is None or opened[0] != env:
                raise ValueError('Mismatched numbered float')
            _, start = opened
            body = active[start:match.end()]
            labels = re.findall(r'\\label\s*\{([^}]+)\}', body)
            if len(labels) != 1:
                raise ValueError('Expected one stable label per numbered object')
            assets = re.findall(r'\\includegraphics\s*(?:\[[^\]]*\]\s*)?\{([^}]+)\}', body)
            objects.append({'kind': 'figure' if env.startswith('figure') else 'table',
                            'label': labels[0], 'line': active[:start].count('\n') + 1,
                            'assets': assets, 'tex': body})
            opened = None
    if opened or len({o['label'] for o in objects}) != len(objects):
        raise ValueError('Unterminated float or duplicate label')
    return objects


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _local(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f'Not a confined repository path: {name}')
    return path


def _git(root: Path, *args: str) -> str | None:
    result = subprocess.run(['git', '-C', str(root), *args], text=True, capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def check_summary_lineage(root: Path, recipe: dict) -> dict:
    """Compare retained block-size aggregates to explicit relocated summary copies.

    Historical path strings are preserved, not silently repaired. Relocation is
    an explicit recipe, not proof that the original producer used today's code.
    Tolerance 1e-12 relative accommodates CSV float serialization; no ratio floor.
    """
    table = _local(root, recipe['table'])
    sources = {}
    rows = list(csv.DictReader(table.open(encoding='utf-8')))
    if not rows:
        raise ValueError(f'Empty numerical evidence: {table}')
    seen = set()
    for row in rows:
        declared = row['source']
        if declared.count(recipe['source_marker']) != 1:
            raise ValueError(f'Unrecognized historical summary path: {declared}')
        suffix = declared.split(recipe['source_marker'], 1)[1]
        source = _local(root, str(Path(recipe['local_source_root']) / suffix))
        if declared not in sources:
            source_rows = list(csv.DictReader(source.open(encoding='utf-8')))
            keyed = {(r['cohort'], r['block_time']): r for r in source_rows}
            if len(keyed) != len(source_rows):
                raise ValueError(f'Duplicate summary keys: {source}')
            sources[declared] = (source, keyed)
        key = (row['fee_schedule'], row['cohort'], row['block_time'])
        if key in seen:
            raise ValueError(f'Duplicate plotted key: {key}')
        seen.add(key)
        original = sources[declared][1][(row['cohort'], row['block_time'])]
        columns = {'n': 'n', 'mean': 'mean', 'std': 'std', recipe['median_column']: 'median',
                   'p2_5': 'p2_5', 'p25': 'p25', 'p75': 'p75', 'p97_5': 'p97_5'}
        for column, source_column in columns.items():
            if not math.isclose(float(row[column]), float(original[source_column]), rel_tol=1e-12, abs_tol=0):
                raise ValueError(f'Summary mismatch {key} {column}')
        if 'median_delta_lvr_x1e3' in row and not math.isclose(
                float(row['median_delta_lvr_x1e3']), float(original['median']) * 1000,
                rel_tol=1e-12, abs_tol=0):
            raise ValueError(f'Median display scaling mismatch: {key}')
    return {'table': recipe['table'], 'rows_verified': len(rows),
            'sources': [{'declared': name, 'resolved': str(path), 'sha256': sha256(path)}
                        for name, (path, _) in sources.items()],
            'interpretation': 'retained_aggregate_agreement_not_independent_replication'}


def freeze_baseline(root: Path, spec: dict, output: Path) -> dict:
    """Copy observed bytes and evidence, with no inferred historical producer identity."""
    if output.exists():
        raise FileExistsError(output)
    root = root.resolve()
    manuscript = _local(root, spec['manuscript'])
    objects = inventory_tex(manuscript.read_text(encoding='utf-8'))
    mapping = spec['objects']
    labels = [o['label'] for o in mapping]
    if len(set(labels)) != len(labels) or set(labels) != {o['label'] for o in objects}:
        raise ValueError('Provenance mapping must cover every active object exactly once')
    if any(o['status'] not in STATUSES or not o['gaps'] for o in mapping):
        raise ValueError('Audit-only statuses require explicit gaps; full reproducibility is not certified')
    by_label = {o['label']: o for o in mapping}
    paths = {spec['manuscript'], *spec.get('freeze_extra', [])}
    for obj in objects:
        obj.update(by_label[obj['label']])
        paths.update(str(Path(spec['manuscript']).parent / p) for p in obj['assets'])
        for field in FILE_FIELDS:
            paths.update(obj.get(field, []))
    resolved = {name: _local(root, name) for name in sorted(paths)}
    if any(output.resolve() == p or output.resolve() in p.parents for p in resolved.values()):
        raise ValueError('Output overlaps frozen inputs')
    numeric_checks = [check_summary_lineage(root, recipe) for recipe in spec.get('summary_checks', [])]
    search = []
    for declared in spec.get('search_roots', []):
        path = Path(declared['path']).expanduser()
        candidates = []
        for rel in declared.get('candidates', []):
            candidate = _local(path, rel)
            candidates.append({'declared': rel, 'resolved': str(candidate), 'available': candidate.exists(),
                               'sha256': sha256(candidate) if candidate.is_file() else None})
        search.append({'path': str(path), 'resolved': str(path.resolve()), 'available': path.is_dir(),
                       'is_mount': path.is_mount(), 'candidates': candidates})
    versions = {}
    for package in ('numpy', 'pandas', 'scipy', 'pyyaml', 'plotly', 'numba', 'pytest', 'matplotlib', 'kaleido'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    manifest = {'schema_version': 1, 'purpose': 'observed_baseline_not_historical_run_certification',
                'created_utc': datetime.now(timezone.utc).isoformat(), 'repository': str(root),
                'git_head_observed': _git(root, 'rev-parse', 'HEAD'),
                'git_branch_observed': _git(root, 'branch', '--show-current'),
                'git_status_observed': _git(root, 'status', '--short', '--untracked-files=normal'),
                'python_observed': sys.version, 'platform_observed': platform.platform(),
                'packages_observed_not_original_lock': versions,
                'manuscript': spec['manuscript'], 'objects': objects, 'files': {},
                'search_scope': 'documented_roots_only_not_global', 'search': search,
                'counts': dict(Counter(o['kind'] for o in objects)),
                'status_counts': dict(Counter(o['status'] for o in objects)),
                'notes': spec.get('notes', []), 'numeric_checks': numeric_checks}
    output.mkdir(parents=True, exist_ok=False)
    for i, (name, path) in enumerate(resolved.items()):
        record = {'resolved': str(path), 'available': path.is_file(), 'sha256': None, 'snapshot': None}
        if path.is_file():
            dest = output / 'files' / f'{i:04d}' / path.name
            dest.parent.mkdir(parents=True)
            original_hash = sha256(path)
            shutil.copyfile(path, dest)
            if sha256(dest) != original_hash or sha256(path) != original_hash:
                raise ValueError(f'Source changed during freeze: {name}')
            record.update(sha256=original_hash, snapshot=str(dest.relative_to(output)), size_bytes=dest.stat().st_size)
        manifest['files'][name] = record
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    fields = ['label', 'kind', 'status', 'numerical', 'generators', 'configs', 'gaps']
    with (output / 'gaps.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for obj in objects:
            writer.writerow({key: '; '.join(obj[key]) if isinstance(obj.get(key), list) else obj.get(key)
                             for key in fields})
    receipt = {name: sha256(output / name) for name in ('manifest.json', 'gaps.csv')}
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return manifest


def verify_baseline(output: Path) -> dict:
    """Validate the frozen baseline offline; hashes attest identity, not truth of lineage."""
    receipt = json.loads((output / 'receipt.json').read_text(encoding='utf-8'))
    if set(receipt) != {'manifest.json', 'gaps.csv'}:
        raise ValueError('Invalid baseline receipt')
    for name, digest in receipt.items():
        if sha256(output / name) != digest:
            raise ValueError(f'Baseline hash mismatch: {name}')
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    count = 0
    for name, record in manifest['files'].items():
        if record['available']:
            path = _local(output, record['snapshot'])
            if not path.is_file() or sha256(path) != record['sha256']:
                raise ValueError(f'Snapshot hash mismatch: {name}')
            count += 1
    return {'files_verified': count, 'objects_verified': len(manifest['objects']), 'counts': manifest['counts'],
            'status_counts': manifest['status_counts']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if not args.verify:
        if args.spec is None:
            parser.error('--spec is required to freeze a new baseline')
        freeze_baseline(args.root, json.loads(args.spec.read_text(encoding='utf-8')), args.output)
    print(json.dumps(verify_baseline(args.output), indent=2))


if __name__ == '__main__':
    main()
