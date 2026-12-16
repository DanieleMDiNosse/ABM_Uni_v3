"""A08 bounded LP-composition sensitivity (token1 numeraire, no refit).

CLI: --config ... --output NEW_DIRECTORY [--validate-only | --verify].
Technical smokes (T2..8), archived T200 pilot and exact authorized T13000 long.
No resume: partial outputs are evidence to inspect, never silently overwritten.
Fee redistribution is a hypothesis, not an enforced sign restriction.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from core.accounting import COHORTS, write_replica_csv
from core.accounting_indexed import verify_accounting
from scripts.analysis import benchmark_fees as b
from scripts.analysis import close_fee_benchmarks as w
from scripts.analysis import demand_mix as d
from scripts.analysis import jit_counterfactuals as j
from scripts.analysis import parallel_fee_benchmarks as parallel

ROOT = b.ROOT
SHARES = [.8, .6, .5, .4, .2]
POLICIES = ['toxicity', 'matched_toxicity']
SEEDS = [1301, 1302, 1303]
LONG_SEEDS = [1501, 1502, 1503]
LONG_SCOPE = 'long_13000_3000_v1'
MATCHED = .0005572202735677404
BASE_METRICS = ['H_y', 'fee_flow_y', 'lvr_flow_residual_y', 'wealth_end_y']
METRICS = BASE_METRICS + [m+'_per_capita' for m in BASE_METRICS]
INVARIANT_DOMAINS = tuple(k for k in b.SHARED if k != 'initial_lp_role')
FILES = d.FILES
NATIVE = d.NATIVE + ['DEX_price', 'CEX_price']
CONTRACT = 'A08_bounded_LP_composition_v1'
DESIGN_FILE = 'configs/experiments/jedc_A08_lp_composition_pilot_v1.yml'
LONG_DESIGN_FILE = 'configs/experiments/jedc_A08_lp_composition_long_v1.yml'


def validate_design(c):
    fields = {'schema_version', 'scope', 'model', 'passive_shares', 'policies',
              'seeds', 'blocks', 'start_block', 'workers', 'baseline'}
    if (not isinstance(c, dict) or set(c) != fields or type(c['schema_version']) is not int
            or c['schema_version'] != 1 or c['model'] != 'Model1'
            or c['passive_shares'] != SHARES or any(type(q) is not float for q in c['passive_shares'])
            or c['policies'] != POLICIES
            or c['seeds'] != (LONG_SEEDS if c['scope'] == LONG_SCOPE else SEEDS)
            or any(type(s) is not int for s in c['seeds']) or c['baseline'] != j.BASELINE):
        raise ValueError('Require exact A08 Model1 matrix, fresh seeds and frozen A05 identity')
    if (type(c['workers']) is not int
            or c['workers'] not in ([10] if c['scope'] == LONG_SCOPE else [1, 2])):
        raise ValueError('Require ten long-run workers or one/two technical workers')
    if type(c['blocks']) is not int or type(c['start_block']) is not int:
        raise ValueError('Require integer horizon/start')
    if c['scope'] == LONG_SCOPE:
        if (c['blocks'], c['start_block']) != (13000, 3000):
            raise ValueError('Long scope requires T13000/start3000')
    elif c['scope'] == 'pilot_200_40_v1':
        if (c['blocks'], c['start_block']) != (200, 40):
            raise ValueError('Pilot requires T200/start40')
    elif c['scope'] == 'technical_smoke':
        if not 2 <= c['blocks'] <= 8 or not 0 < c['start_block'] < c['blocks']:
            raise ValueError('Technical smoke requires T2..8 with positive burn-in')
    else:
        raise ValueError('Unapproved A08 scope')


def plan(c):
    validate_design(c)
    return [dict(model='Model1', passive_share=q, policy=p, seed=s)
            for q in SHARES for p in POLICIES for s in c['seeds']]


def check_fresh_seeds(seeds, root=ROOT):
    """Scan prior YAML configs and manifest seed declarations, not market data."""
    root = Path(root)
    paths = sorted(set(root.glob('configs/**/*.yml')) | set(root.glob('configs/**/*.yaml')) |
                   set(root.glob('abm_results/**/manifest.json')))
    def declared(value):
        found = set()
        if isinstance(value, dict):
            for key, item in value.items():
                if key == 'seed' or key.endswith('_seeds') or key == 'seeds':
                    values = item if isinstance(item, list) else [item]
                    found.update(v for v in values if type(v) is int)
                else:
                    found.update(declared(item))
        elif isinstance(value, list):
            for item in value:
                found.update(declared(item))
        return found
    hashes = {}
    for path in paths:
        rel = str(path.relative_to(root))
        # Own planned runs/retained snapshots cannot make a seed retroactively old.
        if (rel in {DESIGN_FILE, LONG_DESIGN_FILE} or 'source_snapshot' in path.parts or 'historical' in path.parts
                or 'jedc_revision_A08_lp_composition' in path.parts):
            continue
        obj = yaml.safe_load(path.read_text())
        if isinstance(obj, dict) and obj.get('contract') == CONTRACT:
            continue
        if set(seeds) & declared(obj):
            raise ValueError('A08 seed overlap: '+rel)
        hashes[rel] = w.sha(path)
    return hashes


def inputs(c):
    """Read pinned A05 controls without weakening any historical campaign guard.

    A08 explicitly migrates neutral optional fields added after the archive;
    neither archived producer nor old campaign readers are altered.
    """
    import inspect
    validate_design(c)
    origin = ROOT/c['baseline']
    m = json.loads((origin/'manifest.json').read_text())
    files = {rel: digest for rel,digest in j.HISTORICAL_PINS.items()
             if not rel.startswith(j.A06+'/')}
    for rel,digest in files.items():
        if w.sha(b._inside(ROOT,rel)) != digest:
            raise ValueError('Historical identity pin mismatch: '+rel)
    if (set(m['source_hashes']) != b._sources(m['design'])-{'core/jit.py','core/noise_demand.py'}
            or yaml.safe_load((origin/'design.yml').read_text()) != m['design']
            or m['selection_before_evaluation'] is not True
            or m['evaluation_plan_rule'] != b.EVALUATION_RULE):
        raise ValueError('Unsupported historical A05 source/design contract')
    for rel,digest in m['source_hashes'].items():
        if w.sha(b._inside(origin/'source_snapshot',rel)) != digest:
            raise ValueError('Historical source changed')
        files[c['baseline']+'/source_snapshot/'+rel] = digest
    files[c['baseline']+'/design.yml'] = w.sha(origin/'design.yml')
    closure_rel = str(Path(c['baseline']).parent/'execution_A05_closure_v1/closure.json')
    readback_rel = str(Path(c['baseline']).parent/'execution_parallel8_20261031_v1/completed_parent_readback.json')
    closure = json.loads((ROOT/closure_rel).read_text())
    readback = json.loads((ROOT/readback_rel).read_text())
    if (closure['state'] != 'A05_closed_scoped_joint_PnL_DEX_share'
            or closure['scientific_bundle_manifest_sha256'] != w.sha(origin/'manifest.json')
            or closure['readback_sha256'] != w.sha(ROOT/readback_rel)
            or set(readback['artifact_hashes']) != w.ARTIFACTS):
        raise ValueError('Historical closure mismatch')
    for rel,digest in readback['artifact_hashes'].items():
        if w.sha(b._inside(origin,rel)) != digest:
            raise ValueError('Historical control artifact changed')
        files[c['baseline']+'/'+rel] = digest
    frozen = json.loads((origin/'benchmarks_frozen.json').read_text())
    base,count = b._frozen_base(origin,m['design']['source_scenario'])
    migration = {'noise_fee_kappa':0., 'external_impact_scale':1., 'noise_demand_mode':'fee_only'}
    sig = inspect.signature(b.simulate)
    if (set(sig.parameters)-set(base) != set(migration) or set(base)-set(sig.parameters)
            or any(type(sig.parameters[k].default) is not type(value)
                   or sig.parameters[k].default != value for k,value in migration.items())):
        raise ValueError('Current producer needs an explicit A08 parameter migration')
    base = base | migration
    if frozen['Model1']['matched_fees']['toxicity'] != MATCHED:
        raise ValueError('Historical matched toxicity changed; no refit permitted')
    if base['N_LP'] != 100 or base['initial_total_L'] != 500000. or count != 20:
        raise ValueError('Unsupported fixed population/initial seed liquidity contract')
    historical = dict(no_refit=True, artifact_hashes=dict(sorted(files.items())),
        historical_producer_equals_current=False, parameter_migration=migration,
        validation_scope='pinned_A05_closed_control_artifacts_sources_not_full_raw_replay')
    return frozen, base, count, historical


def parameters(c, base, frozen, job):
    if job not in plan(c):
        raise ValueError('Unknown A08 job')
    overrides = dict(fee_mode='toxicity') if job['policy'] == 'toxicity' else dict(
        fee_mode='static', f0=MATCHED, f_min=MATCHED, f_max=MATCHED)
    return b._run_params(base, c, 'Model1', job['seed'], overrides) | dict(
        passive_lp_share=job['passive_share'], config_name='jedc_revision_A08_lp_composition',
        noise_fee_kappa=0., smart_trades_per_second=.16, noise_trades_per_second=.16,
        record_keys=NATIVE)


def source_hashes():
    sources = j._sources() | {'scripts/analysis/lp_composition.py', DESIGN_FILE, LONG_DESIGN_FILE,
                             'tests/test_lp_composition.py', 'tests/test_lp_impact_long.py'}
    return {name: w.sha(ROOT/name) for name in sorted(sources)}


def preflight(c, output):
    """Read-only: no directory, lock, receipt, snapshot or simulation creation."""
    if Path(output).exists():
        raise FileExistsError(output)
    frozen, _, _, historical = inputs(c)
    scans = check_fresh_seeds(c['seeds'])
    return dict(contract=CONTRACT, runs=len(plan(c)), jobs=plan(c), frozen=frozen,
                historical=historical, seed_scan_hashes=scans, source_hashes=source_hashes(),
                scope='validation_only_no_simulation_no_writes')


def check_coupling(receipts):
    """Role assignment/spec changes with mix; only guaranteed domains are paired."""
    for group in receipts.values():
        for other in group[1:]:
            for domain in INVARIANT_DOMAINS:
                if group[0]['domains'].get(domain) != other['domains'].get(domain):
                    raise ValueError('Cross-composition invariant RNG mismatch: '+domain)


def initial_conditions(ledger, params, seed_count, job):
    """Verify exact populations and equal per-strategic-LP initial token1 budgets.

    Bootstrap seed liquidity is independently fixed by effective initial_total_L
    and binomial shape; the ledger witnesses its initial value, not position L.
    """
    b._check_population(ledger, params, seed_count)
    first = {r['cohort']: r for r in ledger['snapshots'] if r['block'] == -1}
    ordinary = sum(first[k]['capital_initial_y'] for k in ['active', 'passive'])
    seed = first['seed']['capital_initial_y']
    w._close(ordinary, seed)
    for cohort in ['active', 'passive']:
        r = first[cohort]
        w._close(r['capital_initial_y'], seed*r['agents']/params['N_LP'])
        w._close(r['wealth_y'], r['capital_initial_y'])
    return job | dict(active_agents=first['active']['agents'], passive_agents=first['passive']['agents'],
        seed_agents=first['seed']['agents'], jit_agents=first['jit']['agents'],
        ordinary_capital_y=ordinary, seed_capital_y=seed,
        aggregate_initial_wealth_y=sum(r['wealth_y'] for r in first.values()),
        per_strategic_lp_budget_y=seed/params['N_LP'],
        configured_initial_total_L=params['initial_total_L'], initial_binom_N=params['initial_binom_N'],
        seed_liquidity_witness='fixed_bootstrap_inputs_and_seed_value_not_independent_position_L_trace')


def _home(root, job):
    return b._inside(root, Path('runs')/str(job['passive_share'])/job['policy']/f"seed{job['seed']}")


def _read(home, params, c, count, job):
    done = json.loads((home/'complete.json').read_text())
    if set(done['hashes']) != set(FILES):
        raise ValueError('Incomplete cell artifact set')
    for name, digest in done['hashes'].items():
        if w.sha(b._inside(home, name)) != digest:
            raise ValueError('Cell artifact changed: '+name)
    load = lambda name: json.loads((home/name).read_text())
    if b._json(load('effective_config.json')) != b._json(params):
        raise ValueError('Effective configuration mismatch')
    ledger, native, receipt = load('ledger.json'), load('native.json'), load('rng_receipt.json')
    draws, funnel = load('draws.json'), load('funnel.json')
    verify_accounting(ledger)
    if ledger['completed_blocks'] != c['blocks'] or ledger['block_time'] != params['block_time']:
        raise ValueError('Ledger horizon mismatch')
    initial = initial_conditions(ledger, params, count, job)
    b._native_check(job, ledger, native, c['start_block'])
    b._check_receipt(receipt, params, count)
    b.check_fee_schedule(native, ledger['swaps'], c['start_block'], c['blocks'],
                         params['f0'] if params['fee_mode'] == 'static' else None)
    d.check_funnel(funnel, draws, native, params)
    snapshots = {(r['block'],r['cohort']): r for r in ledger['snapshots']}
    rows = []
    for estimator, start in [('lifetime_final',0), ('analysis_window',c['start_block'])]:
        for r in w.window_rows(ledger,native,[(start,c['blocks'])],'Model1',job['policy'],job['seed']):
            members = {'ordinary':['active','passive'], 'all_lp':list(COHORTS)}.get(r['cohort'],[r['cohort']])
            row = r | job | dict(estimator=estimator,
                wealth_start_y=sum(snapshots[start-1,k]['wealth_y'] for k in members),
                wealth_end_y=sum(snapshots[c['blocks']-1,k]['wealth_y'] for k in members))
            w._close(row['H_y'], row['fee_flow_y']-row['lvr_flow_residual_y']-row['flash_cost_y'])
            for metric in BASE_METRICS:
                row[metric+'_per_capita'] = row[metric]/row['agents'] if row['agents'] else None
            rows.append(row)
    return rows, [r | job for r in funnel], receipt, initial


def _job(args):
    root, c, base, frozen, count, job, hashes, execute = args
    root = Path(root)
    if source_hashes() != hashes:
        raise ValueError('Producer drift before cell')
    home = _home(root,job)
    params = parameters(c,base,frozen,job) | dict(results_root=str(home/'simulation'))
    if execute:
        home.mkdir(parents=True)  # exclusive: do not reuse or overwrite partial cells
        native, draws, funnel = d.observe(params)
        b._write(home/'effective_config.json',params)
        b._write(home/'native.json',{k: native[k].tolist() if hasattr(native[k],'tolist') else native[k]
                                    for k in NATIVE})
        shutil.copyfile(native['accounting']['path'],home/'ledger.json')
        shutil.copyfile(native['rng_protocol']['receipt_path'],home/'rng_receipt.json')
        b._write(home/'draws.json',draws)
        b._write(home/'funnel.json',funnel)
        b._write(home/'complete.json',dict(hashes={name:w.sha(home/name) for name in FILES}))
    result = _read(home,params,c,count,job)
    if source_hashes() != hashes:
        raise ValueError('Producer drift during cell')
    return result


def statistics(rows, seeds):
    selected = [r for r in rows if r['estimator']=='analysis_window']
    cohorts = sorted({r['cohort'] for r in selected})
    index = {(r['cohort'],r['passive_share'],r['policy'],r['seed']):r for r in selected}
    expected = {(cohort,q,p,s) for cohort in cohorts for q in SHARES for p in POLICIES for s in seeds}
    if not expected or set(index)!=expected or len(index)!=len(selected):
        raise ValueError('Incomplete/duplicate statistics seed matrix')
    summary, paired = [], []
    for cohort in cohorts:
        for q in SHARES:
            for p in POLICIES:
                for metric in METRICS:
                    stat = b._stats([index[cohort,q,p,s][metric] for s in seeds])
                    summary.append(dict(cohort=cohort,passive_share=q,policy=p,metric=metric,**stat,
                        MCSE=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None))
        comparisons = [('policy',q,'toxicity',q,'matched_toxicity') for q in SHARES]
        comparisons += [('composition',q,p,.5,p) for q in SHARES if q!=.5 for p in POLICIES]
        for contrast,q,p,rq,rp in comparisons:
            for metric in METRICS:
                pairs = [(index[cohort,q,p,s][metric],index[cohort,rq,rp,s][metric]) for s in seeds]
                stat = b._stats([x-y if x is not None and y is not None else None for x,y in pairs])
                paired.append(dict(contrast=contrast,cohort=cohort,passive_share=q,policy=p,
                    reference_passive_share=rq,reference_policy=rp,metric=metric,n=stat['n'],
                    available_pairs=stat['available'],status=stat['status'],ddof=1,
                    mean_difference=stat['mean'],SD_difference=stat['SD'],
                    MCSE_difference=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None,
                    interpretation='paired_seed_not_agent_identity_or_significance'))
    return summary, paired


def _collect(root, c, frozen, base, count, hashes, execute):
    args = [(str(root),c,base,frozen,count,job,hashes,execute) for job in plan(c)]
    if c['workers']==1:
        results = [_job(arg) for arg in args]
    else:
        with ProcessPoolExecutor(max_workers=c['workers'],mp_context=multiprocessing.get_context('spawn'),
                                 initializer=parallel._worker_init) as pool:
            results = list(pool.map(_job,args))
    rows, funnels, initial = [], [], []
    receipts = defaultdict(list)
    for job, (new,funnel,receipt,conditions) in zip(plan(c),results):
        rows.extend(new)
        funnels.extend(funnel)
        receipts[job['seed']].append(receipt)
        initial.append(conditions)
    check_coupling(receipts)
    for key in ['ordinary_capital_y','seed_capital_y','aggregate_initial_wealth_y',
                'per_strategic_lp_budget_y','configured_initial_total_L','initial_binom_N']:
        for r in initial[1:]:
            w._close(r[key],initial[0][key])
    summary, paired = statistics(rows,c['seeds'])
    tables = [('replicas.csv',rows),('summary.csv',summary),('paired.csv',paired),
              ('arrival_funnel.csv',funnels),('initial_conditions.csv',initial)]
    result = dict(contract=CONTRACT,scope=c['scope']+'_not_economic_closure',runs=len(args),
        replica_rows=len(rows),accounting_verified=True,initial_budget_invariance_verified=True,
        exact_realized_populations_verified=True,seed_liquidity='fixed_inputs_value_verified_no_position_L_trace',
        no_refit=True,SD_ddof=1,paired_n=len(c['seeds']),
        invariant_rng_domains=list(INVARIANT_DOMAINS),role_assignment_not_assumed_invariant=True)
    return tables,result


def verify(output, expected=None):
    root = Path(output).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    c = manifest['design']
    validate_design(c)
    if expected is not None and c!=expected:
        raise ValueError('Design mismatch')
    hashes = source_hashes()
    if manifest['source_hashes']!=hashes or manifest['jobs']!=plan(c):
        raise ValueError('Producer/design changed')
    for rel,digest in hashes.items():
        if w.sha(b._inside(root/'source_snapshot',rel))!=digest:
            raise ValueError('Source snapshot changed')
    frozen,base,count,historical = inputs(c)
    if manifest['historical']!=historical or manifest['frozen']!=frozen:
        raise ValueError('Historical controls changed')
    for rel,digest in historical['artifact_hashes'].items():
        if w.sha(b._inside(root/'historical',rel))!=digest:
            raise ValueError('Historical copy changed')
    wanted = {_home(root,job)/'complete.json' for job in plan(c)}
    if set(root.glob('runs/*/*/seed*/complete.json'))!=wanted:
        raise ValueError('Run matrix mismatch')
    tables,result = _collect(root,c,frozen,base,count,hashes,False)
    for name,rows in tables:
        b._compare_csv(b._inside(root,name),rows)
    if json.loads((root/'verification.json').read_text())!=result:
        raise ValueError('Verification mismatch')
    return result


def run(c, output):
    pre = preflight(c,output)
    frozen,base,count,historical = inputs(c)
    root = Path(output).resolve()
    root.mkdir(parents=True)  # atomic reservation; existing paths always refused
    for rel,digest in pre['source_hashes'].items():
        dest = root/'source_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/rel,dest)
        if w.sha(dest)!=digest:
            raise ValueError('Producer drift during snapshot')
    for rel,digest in historical['artifact_hashes'].items():
        dest = root/'historical'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/rel,dest)
        if w.sha(dest)!=digest:
            raise ValueError('Historical drift during snapshot')
    b._write(root/'manifest.json',pre | dict(design=c,
        git_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        git_dirty=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--untracked-files=no'],text=True),
        scope=c['scope']))
    tables,result = _collect(root,c,frozen,base,count,pre['source_hashes'],True)
    for name,rows in tables:
        write_replica_csv(root/name,rows)
    b._write(root/'verification.json',result)
    return verify(root,c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only',action='store_true')
    mode.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    result = (preflight(c,args.output) if args.validate_only else
              verify(args.output,c) if args.verify else run(c,args.output))
    print(b._json(result))


if __name__=='__main__':
    main()
