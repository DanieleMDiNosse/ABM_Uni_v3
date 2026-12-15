"""A03 observer of the real scheduler; no production RNG/economic changes.

Single-process instrumentation only. Poisson wrappers return the original value;
profiling reads pre-execution queues and execution-counter increments. Neither
observer hook supplies random values. Run with --config and a NEW --output root.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from core.randomness import IndexedRandomness
from core.utils import load_simulation_parameters
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[2]
RATES = dict(smart_arrivals='smart_trades', noise_arrivals='noise_trades',
             lp_narrow_count='narrow_mints', lp_passive_count='passive_mints',
             lp_burn_count='passive_burns')
LEGACY_VARIABLES = dict(smart_lambda_micro_step='smart_arrivals', noise_lambda_micro_step='noise_arrivals',
                        narrow_mints_lambda_block='lp_narrow_count',
                        passive_mints_lambda_block='lp_passive_count',
                        passive_burns_lambda_block='lp_burn_count')


def observe_simulation(params):
    """Return native output, original Poisson draws and per-block funnel counts.

    Fail closed if the five legacy call sites drift. Hooks are restored on errors.
    LP legacy missing draws remain absent, never replaced by synthetic zero draws.
    """
    if sys.getprofile() is not None:
        raise RuntimeError('A03 observer requires an unprofiled single-process caller')
    source, first = inspect.getsourcelines(simulate)
    sites = {}
    for variable, domain in LEGACY_VARIABLES.items():
        lines = [first+i for i, line in enumerate(source) if 'np.random.poisson('+variable+')' in line]
        if len(lines) != 1:
            raise ValueError('Poisson instrumentation call-site drift: '+domain)
        sites[lines[0]] = domain
    draws, blocks, pending = [], {}, {}
    poisson, indexed_draw = np.random.poisson, IndexedRandomness.draw

    def observed_poisson(mean, *args, **kwargs):
        current = inspect.currentframe()
        if current is None or current.f_back is None:
            raise RuntimeError('Python frame support is required for A03')
        frame = current.f_back
        value = poisson(mean, *args, **kwargs)
        if frame.f_code is simulate.__code__:
            domain = sites.get(frame.f_lineno)
            if domain is None or args or kwargs:
                raise ValueError('Unexpected production Poisson call')
            loc = frame.f_locals
            draws.append(dict(domain=domain, block=loc['t'],
                              second=loc['t']*loc['block_time']+loc['k'] if domain.endswith('arrivals') else None,
                              mean=float(mean), value=int(value)))
        return value

    def observed_indexed(self, domain, key, distribution, *args, **kwargs):
        value = indexed_draw(self, domain, key, distribution, *args, **kwargs)
        if domain in RATES:
            if distribution != 'poisson' or len(args) != 1 or kwargs:
                raise ValueError('Unexpected indexed arrival signature')
            second = int(key[0]) if domain.endswith('arrivals') else None
            block = int(key[0])//params['block_time'] if second is not None else int(key[0])
            draws.append(dict(domain=domain, block=block,
                              second=second, mean=float(args[0]), value=int(value)))
        return value

    def profile(frame, event, _arg):
        if frame.f_code.co_filename != simulate.__code__.co_filename:
            return
        name = frame.f_code.co_name
        if name == 'execute_mempool_orders' and event == 'call':
            loc = frame.f_back.f_locals
            t = loc['t']
            lps = {lp.id: lp for lp in loc['LPs']}
            due = [loc['LPs'][i] for i in loc['due']]
            row = dict(block=t, passive_burn_slots=sum(len(lp.positions) for lp in due if lp.is_passive),
                       narrow_candidates=sum(not lp.is_passive for lp in due),
                       passive_candidates=sum(bool(lp.is_passive) for lp in due))
            for cohort in ['narrow_mint', 'passive_mint', 'passive_burn', 'active_burn', 'recenter']:
                row[cohort+'_queued'] = row[cohort+'_exec'] = 0
            for role in ['smart', 'noise']:
                row[role+'_arrivals'] = sum(d['value'] for d in draws
                                            if d['block'] == t and d['domain'] == role+'_arrivals')
                row[role+'_queued'] = sum(o.get('type') == 'swap' and o.get('agent') == role
                                          for o in loc['mempool_orders'])
            for o in loc['mempool_orders']:
                typ = o['type']
                if typ in ['lp_mint', 'lp_burn']:
                    passive = lps[o['lp_id']].is_passive
                    cohort = ('passive_' if passive else ('narrow_' if typ == 'lp_mint' else 'active_'))+typ[3:]
                    row[cohort+'_queued'] += 1
                elif typ == 'lp_recenter':
                    row['recenter_queued'] += 1
            blocks[t] = row
        elif name == '_exec_one' and event in ['call', 'return']:
            loc = frame.f_locals
            o = loc['o']
            if o['type'] not in ['lp_mint', 'lp_burn', 'lp_recenter']:
                return
            parent = frame.f_back.f_locals
            if event == 'call':
                pending[id(frame)] = parent['executed_lp_events']
            else:
                before = pending.pop(id(frame))
                delta = parent['executed_lp_events']-before
                outer = frame.f_back.f_back.f_locals
                if o['type'] == 'lp_recenter':
                    cohort = 'recenter'
                else:
                    lp = next(lp for lp in outer['LPs'] if lp.id == o['lp_id'])
                    prefix = 'passive_' if lp.is_passive else ('narrow_' if o['type'] == 'lp_mint' else 'active_')
                    cohort = prefix+o['type'][3:]
                blocks[outer['t']][cohort+'_exec'] += delta
        elif name == 'execute_mempool_orders' and event == 'return':
            outer, loc = frame.f_back.f_locals, frame.f_locals
            row = blocks[outer['t']]
            for role in ['smart', 'noise']:
                row[role+'_cex_exec'] = int(outer['sr_cex_execs_this']) if role == 'smart' else 0
                row[role+'_dex_exec'] = int(loc['executed_'+role+'_swaps'])
                row[role+'_prequeue_noop'] = row[role+'_arrivals']-row[role+'_queued']-row[role+'_cex_exec']
                row[role+'_postqueue_noop'] = row[role+'_queued']-row[role+'_dex_exec']

    with (patch.object(np.random, 'poisson', observed_poisson),
          patch.object(IndexedRandomness, 'draw', observed_indexed)):
        try:
            sys.setprofile(profile)
            out = simulate(**params)
        finally:
            sys.setprofile(None)
    if len(blocks) != params['T'] or pending:
        raise ValueError('Incomplete scheduler observation')
    ordered = [blocks[t] for t in range(params['T'])]
    for role in ['smart', 'noise']:
        native = out['total_smart_router_swaps' if role == 'smart' else 'total_noise_trader_swaps']
        if sum(b[role+'_dex_exec']+b[role+'_cex_exec'] for b in ordered) != native:
            raise ValueError('Observer/native execution count mismatch')
    return out, draws, ordered


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check(c):
    if type(c.get('schema_version')) is not int or c['schema_version'] != 1:
        raise ValueError('Require schema_version=1')
    for field in ['block_times', 'seeds']:
        seq = c.get(field, [])
        minimum = 2 if field == 'block_times' else 0
        if not isinstance(seq, list) or not seq or any(type(x) is not int or x < minimum for x in seq):
            raise ValueError('Invalid '+field)
        if len(set(seq)) != len(seq):
            raise ValueError('Duplicate '+field)
    horizon = c.get('horizon_seconds')
    if type(horizon) is not int or horizon < 1 or any(horizon % B for B in c['block_times']):
        raise ValueError('horizon_seconds must be divisible by every block_time')
    if c.get('rate_units') != ['per_second', 'per_block'] or c.get('protocols') != ['legacy', 'indexed_v1']:
        raise ValueError('Require both rate_units and protocols in canonical order')
    path = (ROOT/c['source_scenario']).resolve()
    if ROOT not in path.parents or not path.is_file():
        raise ValueError('source_scenario must be a repository file')
    _, base = load_simulation_parameters(path, simulate)
    for name in RATES.values():
        value = base.get(name+'_per_second')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Audit requires finite positive per-second base rates')
    return base


def _write_csv(path, rows):
    with path.open('x', newline='') as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_audit(c, output):
    """Run a bounded factorial scheduling audit with frozen sources/configuration."""
    base = _check(c)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    sources = [str(p.relative_to(ROOT)) for p in sorted((ROOT/'core').glob('*.py'))]
    sources += ['scripts/run.py', 'scripts/analysis/audit_arrivals.py', 'pyproject.toml', c['source_scenario']]
    hashes = {rel: _hash(ROOT/rel) for rel in sources}
    output.mkdir(parents=True)
    for rel in sources:
        dest = output/'source_snapshot'/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT/rel).read_bytes())
    (output/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
    runs, draws_all, blocks_all, summary = [], [], [], []
    for protocol in c['protocols']:
        for units in c['rate_units']:
            for B in c['block_times']:
                for seed in c['seeds']:
                    tag = f'{protocol}_{units}_B{B}_seed{seed}'
                    params = base | dict(T=c['horizon_seconds']//B, block_time=B, seed=seed,
                                         rng_protocol=protocol, rng_trace=False, results_root=output/'runs'/tag,
                                         light_mode=True, visualize=False, liquidity_for_gif=False, verbose=False)
                    for name in RATES.values():
                        params[name+'_per_second'] = base[name+'_per_second'] if units == 'per_second' else None
                        params[name+'_per_block'] = base[name+'_per_second'] if units == 'per_block' else None
                    native, draws, blocks = observe_simulation(params)
                    pfile = output/'runs'/tag/'effective_config.yml'
                    pfile.parent.mkdir(parents=True, exist_ok=True)
                    snapshot = {k: str(v) if isinstance(v, Path) else v for k, v in params.items()}
                    pfile.write_text(yaml.safe_dump(snapshot))
                    native_counts = {k: native[k] for k in ['total_smart_router_swaps', 'total_noise_trader_swaps',
                                                           'smart_router_swaps_rejected_slippage',
                                                           'noise_trader_swaps_rejected_slippage']}
                    run = dict(run=tag, protocol=protocol, rate_units=units, block_time=B, seed=seed,
                               effective_config=str(pfile.relative_to(output)), native_counts=native_counts)
                    if protocol == 'indexed_v1':
                        run['rng_receipt'] = str(Path(native['rng_protocol']['receipt_path']).relative_to(output))
                    runs.append(run)
                    draws_all.extend(dict(run=tag, **d) for d in draws)
                    blocks_all.extend(dict(run=tag, **b) for b in blocks)
                    row = {k: run[k] for k in ['run', 'protocol', 'rate_units', 'block_time', 'seed']}
                    row['physical_seconds'] = c['horizon_seconds']
                    row.update({k: sum(b[k] for b in blocks) for k in blocks[0] if k != 'block'})
                    summary.append(row)
    for name, rows in [('draws', draws_all), ('blocks', blocks_all)]:
        (output/(name+'.jsonl')).write_text(''.join(json.dumps(row, sort_keys=True)+'\n' for row in rows))
    _write_csv(output/'summary.csv', summary)
    if any(_hash(ROOT/rel) != sha for rel, sha in hashes.items()):
        raise ValueError('Producer changed during audit')
    manifest = dict(scope='arrival_semantics_not_economic_comparison', design=c, runs=runs,
                    source_hashes=hashes, python=sys.version, numpy=np.__version__, platform=platform.platform(),
                    git_head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    gate_policy=dict(min_samples=30, standard_errors=6, variance_ddof=1),
                    artifact_hashes={str(p.relative_to(output)): _hash(p)
                                     for p in sorted(output.rglob('*')) if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return verify_audit(output, expected_design=c)


def verify_audit(output, *, expected_design=None):
    """Reconcile clocks, conversion, selected counts, funnels and moment gates offline."""
    output = Path(output).resolve()
    m = json.loads((output/'manifest.json').read_text())
    c = m['design']
    if expected_design is not None and c != expected_design:
        raise ValueError('Expected design mismatch')
    for rel, sha in m['artifact_hashes'].items():
        p = (output/rel).resolve()
        if output not in p.parents or not p.is_file() or _hash(p) != sha:
            raise ValueError('Artifact hash mismatch: '+rel)
    for rel, sha in m['source_hashes'].items():
        if _hash(output/'source_snapshot'/rel) != sha:
            raise ValueError('Source hash mismatch: '+rel)
    draws = [json.loads(line) for line in (output/'draws.jsonl').read_text().splitlines()]
    blocks = [json.loads(line) for line in (output/'blocks.jsonl').read_text().splitlines()]
    by_draw, by_block, groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for d in draws:
        by_draw[d['run']].append(d)
    for b in blocks:
        by_block[b['run']].append(b)
    tags = [r['run'] for r in m['runs']]
    if (len(tags) != len(set(tags)) or set(by_draw)-set(tags) or set(by_block) != set(tags)
            or any(d['domain'] not in RATES for d in draws)):
        raise ValueError('Unknown or duplicate run/domain identity')
    frozen_base = yaml.safe_load((output/'source_snapshot'/c['source_scenario']).read_text())['simulate']
    with (output/'summary.csv').open(newline='') as h:
        summary = list(csv.DictReader(h))
    if len(summary) != len(tags) or [row['run'] for row in summary] != tags:
        raise ValueError('Summary run population mismatch')
    if m['gate_policy'] != dict(min_samples=30, standard_errors=6, variance_ddof=1):
        raise ValueError('Unsupported gate policy')
    expected = {(p, u, B, s) for p in c['protocols'] for u in c['rate_units']
                for B in c['block_times'] for s in c['seeds']}
    actual = [(r['protocol'], r['rate_units'], r['block_time'], r['seed']) for r in m['runs']]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Run population mismatch')
    for run in m['runs']:
        tag, B = run['run'], run['block_time']
        params = yaml.safe_load((output/run['effective_config']).read_text())
        nblocks = c['horizon_seconds']//B
        identity = dict(seed=run['seed'], block_time=B, rng_protocol=run['protocol'], T=nblocks)
        if any(params[k] != value for k, value in identity.items()):
            raise ValueError('Effective configuration identity mismatch')
        for name in RATES.values():
            chosen = name+'_'+run['rate_units']
            other = name+('_per_block' if run['rate_units'] == 'per_second' else '_per_second')
            if params[chosen] != frozen_base[name+'_per_second'] or params[other] is not None:
                raise ValueError('Effective rate specification mismatch')
        bs, ds = by_block[tag], by_draw[tag]
        if [b['block'] for b in bs] != list(range(nblocks)):
            raise ValueError('Block clock mismatch')
        expected_summary = {k: run[k] for k in ['run', 'protocol', 'rate_units', 'block_time', 'seed']}
        expected_summary['physical_seconds'] = c['horizon_seconds']
        expected_summary.update({k: sum(b[k] for b in bs) for k in bs[0] if k not in ['run', 'block']})
        if summary[tags.index(tag)] != {k: str(v) for k, v in expected_summary.items()}:
            raise ValueError('Summary aggregation mismatch')
        for b in bs:
            if any(type(v) is not int or v < 0 for k, v in b.items() if k != 'run'):
                raise ValueError('Invalid block count')
            for cohort in ['narrow_mint', 'passive_mint', 'passive_burn', 'active_burn', 'recenter']:
                if b[cohort+'_exec'] > b[cohort+'_queued']:
                    raise ValueError('LP execution exceeds queued intents: '+cohort)
        for domain, name in RATES.items():
            trader = domain.endswith('arrivals')
            rate = params[name+'_'+run['rate_units']]
            mean = rate if trader == (run['rate_units'] == 'per_second') else (rate/B if trader else rate*B)
            dd = [d for d in ds if d['domain'] == domain]
            keys = [d['second'] if trader else d['block'] for d in dd]
            if len(keys) != len(set(keys)):
                raise ValueError('Duplicate draw identity')
            if trader or run['protocol'] == 'indexed_v1':
                if keys != list(range(c['horizon_seconds'] if trader else nblocks)):
                    raise ValueError('Potential draw clock mismatch')
            for d in dd:
                if d['mean'] != mean or type(d['value']) is not int or d['value'] < 0:
                    raise ValueError('Draw rate/value mismatch')
                if type(d['block']) is not int or d['block'] not in range(nblocks):
                    raise ValueError('Draw block clock mismatch')
                if trader and (type(d['second']) is not int or d['block'] != d['second']//B):
                    raise ValueError('Draw physical-clock mismatch')
                if not trader and d['second'] is not None:
                    raise ValueError('LP targets are not sampled per second')
            for b in bs:
                selected = [d for d in dd if d['block'] == b['block']]
                value = sum(d['value'] for d in selected)
                if trader:
                    if b[domain] != value:
                        raise ValueError('Arrival draw total mismatch')
                else:
                    prefix, candidates = {'lp_narrow_count': ('narrow_mint', b['narrow_candidates']),
                                          'lp_passive_count': ('passive_mint', b['passive_candidates']),
                                          'lp_burn_count': ('passive_burn', b['passive_burn_slots'])}[domain]
                    if run['protocol'] == 'legacy' and len(selected) != int(candidates > 0):
                        raise ValueError('Legacy eligibility/draw mismatch')
                    target = (min(value, candidates) if domain == 'lp_burn_count' else value) if candidates else 0
                    if b[prefix+'_queued'] != target or not 0 <= b[prefix+'_exec'] <= target:
                        raise ValueError('LP target/selection/execution mismatch')
            if trader or run['protocol'] == 'indexed_v1':
                # Pool block counts, not executions or an endogenous selected LP sample.
                values = [sum(d['value'] for d in dd if d['block'] == b['block']) for b in bs]
                groups[(run['protocol'], run['rate_units'], B, domain, mean*B if trader else mean)].extend(values)
        for role in ['smart', 'noise']:
            for b in bs:
                suffixes = ['arrivals', 'queued', 'cex_exec', 'dex_exec', 'prequeue_noop', 'postqueue_noop']
                if any(b[role+'_'+suffix] < 0 for suffix in suffixes):
                    raise ValueError('Negative funnel count')
                if b[role+'_arrivals'] != b[role+'_queued']+b[role+'_cex_exec']+b[role+'_prequeue_noop']:
                    raise ValueError('Prequeue conservation mismatch')
                if b[role+'_queued'] != b[role+'_dex_exec']+b[role+'_postqueue_noop']:
                    raise ValueError('Postqueue conservation mismatch')
            count = sum(b[role+'_dex_exec']+b[role+'_cex_exec'] for b in bs)
            native_key = 'total_smart_router_swaps' if role == 'smart' else 'total_noise_trader_swaps'
            if count != run['native_counts'][native_key]:
                raise ValueError('Native count mismatch')
            slip_key = ('smart_router_swaps_rejected_slippage' if role == 'smart'
                        else 'noise_trader_swaps_rejected_slippage')
            if not 0 <= run['native_counts'][slip_key] <= sum(b[role+'_postqueue_noop'] for b in bs):
                raise ValueError('Slippage rejection count mismatch')
    gates = []
    for (p, u, B, domain, mean), values in sorted(groups.items()):
        n = len(values)
        observed_mean = float(np.mean(values))
        observed_variance = float(np.var(values, ddof=1)) if n > 1 else None
        # Poisson central fourth moment implies Var(s^2)=lambda/n+2lambda^2/(n-1).
        mean_tolerance = 6*math.sqrt(mean/n)
        variance_tolerance = 6*math.sqrt(mean/n+2*mean*mean/(n-1)) if n > 1 else None
        passed = (abs(observed_mean-mean) <= mean_tolerance and
                  abs(observed_variance-mean) <= variance_tolerance) if n >= 30 else None
        gates.append(dict(protocol=p, rate_units=u, block_time=B, domain=domain, samples=n,
                          expected_mean=mean, observed_mean=observed_mean, observed_variance_ddof1=observed_variance,
                          mean_tolerance_6se=mean_tolerance, variance_tolerance_6se=variance_tolerance,
                          passed=passed, status='evaluated' if n >= 30 else 'insufficient_samples'))
    if any(g['passed'] is False for g in gates):
        raise ValueError('Poisson moment gate failed')
    result = dict(scope=m['scope'], runs_verified=len(actual), draws_verified=len(draws), blocks_verified=len(blocks),
                  clock_rate_funnel_checks_passed=True, moment_gates=gates,
                  legacy_lp_unconditional_moment_gates='not_applicable_endogenous_draw_selection',
                  limitation='Observed scheduler semantics only; no economic block-time invariance or calibration')
    (output/'verification.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    result = verify_audit(args.output, expected_design=c) if args.verify else run_audit(c, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != 'moment_gates'}, indent=2))


if __name__ == '__main__':
    main()
