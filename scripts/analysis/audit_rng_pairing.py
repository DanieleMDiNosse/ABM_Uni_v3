"""A02: short input-coupling audit, not an economic policy comparison.

Run a new versioned root with --config/--output; --verify reconciles retained
traces without rerunning the ABM. Hashes prove integrity, not authentication.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import yaml

from core.utils import load_simulation_parameters
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[2]
SHARED = ('market', 'smart_arrivals', 'noise_arrivals', 'smart_side', 'noise_side',
          'smart_notional', 'noise_notional', 'initial_lp_role', 'initial_review',
          'initial_kout', 'width_noise', 'theta_schedule', 'jit_attempt',
          'lp_narrow_count', 'lp_passive_count', 'lp_burn_count')


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _check(c):
    if c.get('schema_version') != 1 or type(c.get('blocks')) is not int or c['blocks'] < 1:
        raise ValueError('Require schema_version=1 and positive integer blocks')
    seeds = c.get('seeds', [])
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Require unique nonnegative integer seeds')
    if c.get('policies') != ['static', 'volatility_cex']:
        raise ValueError('This bounded audit requires policies static and volatility_cex')
    source = (ROOT/c['source_scenario']).resolve()
    if ROOT not in source.parents or not source.is_file():
        raise ValueError('source_scenario must be a repository file')
    return source


def _last(out, key):
    values = out[key]
    return float(values[-1]) if len(values) else None


def run_audit(c, output):
    """Freeze source/input identity and execute both protocols at the declared seeds."""
    source = _check(c)
    _, base = load_simulation_parameters(source, simulate_func=simulate)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    # Freeze before any simulation; tests and historical/manuscript assets are not producers.
    sources = [str(p.relative_to(ROOT)) for p in sorted((ROOT/'core').glob('*.py'))]
    sources += ['scripts/run.py', 'scripts/analysis/common.py', 'scripts/analysis/audit_rng_pairing.py',
                'scripts/analysis/run_paper_figures.py', 'scripts/visualize_distributions.py',
                'pyproject.toml', c['source_scenario']]
    source_hashes = {rel: _hash(ROOT/rel) for rel in sources}
    output.mkdir(parents=True, exist_ok=False)
    for rel in sources:
        target = output/'source_snapshot'/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/rel).read_bytes())
    (output/'design_snapshot.yml').write_text(yaml.safe_dump(c, sort_keys=False))
    indexed_runs, legacy_market, summary = [], {}, []
    for protocol in ['legacy', 'indexed_v1']:
        for seed in c['seeds']:
            for policy in c['policies']:
                tag = f'{protocol}_{policy}_seed{seed}'
                run_root = output/'runs'/tag
                params: dict[str, Any] = base | dict(T=c['blocks'], seed=seed, fee_mode=policy, results_root=run_root,
                                     rng_protocol=protocol, rng_trace=protocol == 'indexed_v1',
                                     visualize=False, light_mode=False, verbose=False, liquidity_for_gif=False)
                # Instrument only the legacy audit, not the production simulator. Preserve
                # the draw's arguments/order/return. Market normals are recognized by stack,
                # including the unchanged _normal_draws list comprehension.
                captured = []
                original = np.random.normal

                def observed(*args, **kwargs):
                    current = inspect.currentframe()
                    frame = current.f_back if current is not None else None
                    names = []
                    for _ in range(4):
                        if frame is None:
                            break
                        names.append(frame.f_code.co_name)
                        frame = frame.f_back
                    value = original(*args, **kwargs)
                    if '_normal_draws' in names or '_diffuse_heston' in names:
                        captured.append(float(value))
                    return value

                if protocol == 'legacy':
                    with patch.object(np.random, 'normal', observed):
                        out = simulate(**params)
                    legacy_market[(seed, policy)] = captured
                    (run_root/'legacy_market_normals.json').write_text(json.dumps(captured)+'\n')
                else:
                    out = simulate(**params)
                    receipt = out['rng_protocol']
                    indexed_runs.append({'seed': seed, 'policy': policy,
                                         'receipt': str(Path(receipt['receipt_path']).relative_to(output)),
                                         'trace': str(Path(receipt['trace_path']).relative_to(output))})
                # Normalize only filesystem paths for a portable effective-input snapshot.
                snapshot = {k: str(v) if isinstance(v, Path) else v for k, v in params.items()}
                (run_root/'effective_config.yml').write_text(yaml.safe_dump({'simulate': snapshot}, sort_keys=False))
                summary.append({'protocol': protocol, 'seed': seed, 'policy': policy,
                                'cex_price_final': _last(out, 'CEX_price'),
                                'dex_price_final': _last(out, 'DEX_price'),
                                'lp_passive_pnl_final': _last(out, 'lp_pnl_passive'),
                                'lp_active_pnl_final': _last(out, 'lp_pnl_active'),
                                'smart_cex_executions': int(np.sum(out['smart_router_cex_exec_count'])),
                                'smart_dex_executions': int(np.sum(out['smart_router_dex_exec_count']))})
    with (output/'summary.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    divergence = []
    draws_per_second = (2*base['cex_heston_substeps'] if base['cex_sigma_mode'] == 'heston' else 1)
    for seed in c['seeds']:
        a, b = [legacy_market[(seed, policy)] for policy in c['policies']]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        divergence.append({'seed': seed, 'first_different_market_normal_ordinal': first,
                           'first_different_physical_second': first//draws_per_second if first is not None else None,
                           'normal_count_per_policy': [len(a), len(b)]})
    if any(_hash(ROOT/rel) != sha for rel, sha in source_hashes.items()):
        raise ValueError('Source/config changed during RNG audit; do not certify this root')
    manifest = {'scope': 'input_coupling_not_economic_policy_validation', 'design': c,
                'source_hashes': source_hashes, 'indexed_runs': indexed_runs, 'legacy_divergence': divergence,
                'head_observed_not_historical_attribution': subprocess.check_output(
                    ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                'file_hashes': {str(p.relative_to(output)): _hash(p) for p in sorted(output.rglob('*')) if p.is_file()}}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    return verify_audit(output, expected_design=c)


def verify_audit(output, *, expected_design=None):
    """Check archived identity, trace accounting, address replay and paired intersections."""
    output = Path(output).resolve()
    m = json.loads((output/'manifest.json').read_text())
    if expected_design is not None and m['design'] != expected_design:
        raise ValueError('Expected design mismatch')
    for rel, sha in m['file_hashes'].items():
        path = (output/rel).resolve()
        if output not in path.parents or not path.is_file() or _hash(path) != sha:
            raise ValueError(f'Artifact hash mismatch: {rel}')
    for rel, sha in m['source_hashes'].items():
        if _hash(output/'source_snapshot'/rel) != sha:
            raise ValueError(f'Source snapshot hash mismatch: {rel}')
    receipts, traces, rows_verified = {}, {}, 0
    expected_runs = {(s, p) for s in m['design']['seeds'] for p in m['design']['policies']}
    observed_runs = {(r['seed'], r['policy']) for r in m['indexed_runs']}
    if observed_runs != expected_runs or len(m['indexed_runs']) != len(expected_runs):
        raise ValueError('Indexed run population mismatch')
    for run in m['indexed_runs']:
        key = (run['seed'], run['policy'])
        receipt = json.loads((output/run['receipt']).read_text())
        raw = (output/run['trace']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != receipt['trace_sha256']:
            raise ValueError('Trace hash mismatch')
        if receipt['protocol'] != 'indexed_v1' or receipt['seed'] != run['seed']:
            raise ValueError('Receipt identity mismatch')
        if tuple(receipt['shared_exogenous_domains']) != SHARED:
            raise ValueError('Shared-domain scope mismatch')
        rows = [json.loads(line) for line in raw.decode().splitlines()]
        domains, by_key = {}, {}
        for row in rows:
            address = _json(['indexed_v1', run['seed'], row['domain'], row['key'], row['distribution']])
            if address in by_key:
                raise ValueError('Duplicate draw address')
            by_key[address] = row
            # Independent address reconstruction; no call to the production RNG helper.
            entropy = np.frombuffer(hashlib.sha256(address.encode()).digest(), dtype='<u4').tolist()
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
            expected = getattr(rng, row['distribution'])(*row['args'], **row['kwargs'])
            if not np.array_equal(np.asarray(row['value']), expected):
                raise ValueError('Indexed draw replay mismatch')
            domains.setdefault(row['domain'], []).append(row)
        for domain, group in domains.items():
            sha = hashlib.sha256(''.join(_json(row)+'\n' for row in group).encode()).hexdigest()
            if receipt['domains'][domain] != {'draws': len(group), 'sha256': sha}:
                raise ValueError('Domain count/hash mismatch')
        if set(domains) != set(receipt['domains']):
            raise ValueError('Missing domain in receipt/trace')
        spec = receipt['effective_exogenous_spec']
        seconds = m['design']['blocks']*spec['block_time']
        substeps = spec['cex_heston_substeps'] if spec['cex_sigma_mode'] == 'heston' else 1
        market = domains.get('market', [])
        if [r['key'] for r in market] != [[s, j] for s in range(seconds) for j in range(substeps)]:
            raise ValueError('Physical market clock mismatch')
        for role in ['smart', 'noise']:
            arrivals = domains.get(role+'_arrivals', [])
            if spec[role+'_lambda_per_second'] > 0 and [r['key'] for r in arrivals] != [[s] for s in range(seconds)]:
                raise ValueError('Arrival physical-clock mismatch')
            expected_keys = [[row['key'][0], i] for row in arrivals for i in range(row['value'])]
            for mark in ['side', 'notional']:
                if [r['key'] for r in domains.get(role+'_'+mark, [])] != expected_keys:
                    raise ValueError('Trader original-arrival mark coverage mismatch')
        receipts[key], traces[key] = receipt, by_key
        rows_verified += len(rows)
    common_count = 0
    for seed in m['design']['seeds']:
        a, b = [(seed, policy) for policy in m['design']['policies']]
        if receipts[a]['effective_exogenous_spec'] != receipts[b]['effective_exogenous_spec']:
            raise ValueError('Incompatible paired exogenous specifications')
        for domain in SHARED:
            if receipts[a]['domains'].get(domain) != receipts[b]['domains'].get(domain):
                raise ValueError(f'Policy-dependent exogenous inputs: {domain}')
        for address in traces[a].keys() & traces[b].keys():
            if traces[a][address] != traces[b][address]:
                raise ValueError('Common conditional input differs')
            common_count += address.find('conditional_') >= 0
    result = {'scope': m['scope'], 'paired_policy_seed_runs': len(receipts),
              'shared_exogenous_inputs_identical': True, 'conditional_common_draws_identical': True,
              'conditional_common_addresses_verified': common_count, 'trace_rows_verified': rows_verified,
              'legacy_divergence': m['legacy_divergence'], 'source_files_verified': len(m['source_hashes']),
              'limitation': 'Recorded inputs/clock/address law only; not economic conclusions or authentication'}
    (output/'verification.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    result = (verify_audit(args.output, expected_design=c) if args.verify else run_audit(c, args.output))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
