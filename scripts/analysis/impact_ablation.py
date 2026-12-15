"""A09 external-impact off/on counterfactual; exact bounded scopes, no refit.

Use --validate-only for read-only preflight, --verify for full artifact readback.
Price paths are endogenous: paired primitive market draws do not imply equal CEX.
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
from core.accounting import write_replica_csv
from scripts.analysis import lp_composition as a
from scripts.analysis import benchmark_fees as b
from scripts.analysis import close_fee_benchmarks as w
from scripts.analysis import demand_mix as d
from scripts.analysis import parallel_fee_benchmarks as parallel

ROOT = b.ROOT
SCALES = [1., 0.]
POLICIES = a.POLICIES
SEEDS = [1401, 1402, 1403]
LONG_SEEDS = [1601, 1602, 1603]
LONG_SCOPE = 'long_13000_3000_v1'
METRICS = b.METRICS + ['wealth_end_y']
NATIVE = d.NATIVE + ['DEX_price', 'CEX_price']
CONTRACT = 'A09_bounded_external_impact_v1'
DESIGN_FILE = 'configs/experiments/jedc_A09_impact_pilot_v1.yml'
LONG_DESIGN_FILE = 'configs/experiments/jedc_A09_impact_long_v1.yml'


def validate_design(c):
    fields = {'schema_version','scope','model','impact_scales','policies','seeds',
              'blocks','start_block','workers','baseline'}
    if (not isinstance(c,dict) or set(c)!=fields or type(c['schema_version']) is not int
            or c['schema_version']!=1 or c['model']!='Model1' or c['impact_scales']!=SCALES
            or any(type(x) is not float for x in c['impact_scales'])
            or c['policies']!=POLICIES
            or c['seeds']!=(LONG_SEEDS if c['scope']==LONG_SCOPE else SEEDS)
            or any(type(s) is not int for s in c['seeds']) or c['baseline']!=a.j.BASELINE):
        raise ValueError('Require exact A09 impact matrix, fresh seeds and frozen baseline')
    if type(c['workers']) is not int or c['workers'] not in ([10] if c['scope']==LONG_SCOPE else [1,2]):
        raise ValueError('Require ten long-run workers or one/two technical workers')
    if type(c['blocks']) is not int or type(c['start_block']) is not int:
        raise ValueError('Require integer horizon/start')
    if c['scope']==LONG_SCOPE:
        if (c['blocks'],c['start_block'])!=(13000,3000):
            raise ValueError('Long scope requires T13000/start3000')
    elif c['scope']=='pilot_200_40_v1':
        if (c['blocks'],c['start_block'])!=(200,40):
            raise ValueError('Pilot requires T200/start40')
    elif c['scope']=='technical_smoke':
        if not 2 <= c['blocks'] <= 8 or not 0 < c['start_block'] < c['blocks']:
            raise ValueError('Technical smoke requires T2..8 and positive burn-in')
    else:
        raise ValueError('Unapproved A09 scope')


def plan(c):
    validate_design(c)
    return [dict(model='Model1',passive_share=.5,impact_scale=q,policy=p,seed=s)
            for q in SCALES for p in POLICIES for s in c['seeds']]


def inputs(c):
    """Reuse the exact A08 pinned closed-A05 reader, not legacy campaign guards."""
    validate_design(c)
    control = yaml.safe_load((ROOT/a.DESIGN_FILE).read_text())
    return a.inputs(control)


def parameters(c, base, frozen, job):
    if job not in plan(c):
        raise ValueError('Unknown A09 job')
    override = dict(fee_mode='toxicity') if job['policy']=='toxicity' else dict(
        fee_mode='static',f0=a.MATCHED,f_min=a.MATCHED,f_max=a.MATCHED)
    return b._run_params(base,c,'Model1',job['seed'],override) | dict(
        passive_lp_share=.5,external_impact_scale=job['impact_scale'],noise_fee_kappa=0.,
        smart_trades_per_second=.16,noise_trades_per_second=.16,
        config_name='jedc_revision_A09_impact',record_keys=NATIVE)


def check_fresh_seeds(seeds, root=ROOT):
    """Scan historical config/manifests; exempt only own declared contract."""
    root = Path(root)
    def declared(obj):
        values = set()
        if isinstance(obj,dict):
            for key,value in obj.items():
                if key=='seed' or key=='seeds' or key.endswith('_seeds'):
                    values.update(x for x in (value if isinstance(value,list) else [value]) if type(x) is int)
                else:
                    values.update(declared(value))
        elif isinstance(obj,list):
            for value in obj:
                values.update(declared(value))
        return values
    hashes = {}
    paths = set(root.glob('configs/**/*.yml')) | set(root.glob('configs/**/*.yaml')) | set(root.glob('abm_results/**/manifest.json'))
    for path in sorted(paths):
        rel = str(path.relative_to(root))
        if rel in {DESIGN_FILE,LONG_DESIGN_FILE} or 'source_snapshot' in path.parts or 'historical' in path.parts:
            continue
        obj = yaml.safe_load(path.read_text())
        if isinstance(obj,dict) and obj.get('contract')==CONTRACT:
            continue
        if set(seeds) & declared(obj):
            raise ValueError('A09 seed overlap: '+rel)
        hashes[rel] = w.sha(path)
    return hashes


def source_hashes():
    names = set(a.source_hashes()) | {DESIGN_FILE,LONG_DESIGN_FILE,'scripts/analysis/impact_ablation.py',
        'tests/test_impact_driver.py','tests/test_impact_ablation.py'}
    return {name:w.sha(ROOT/name) for name in sorted(names)}


def preflight(c, output):
    if Path(output).exists():
        raise FileExistsError(output)
    frozen,_,_,historical = inputs(c)
    return dict(contract=CONTRACT,runs=len(plan(c)),jobs=plan(c),frozen=frozen,
        historical=historical,seed_scan_hashes=check_fresh_seeds(c['seeds']),
        source_hashes=source_hashes(),scope='validation_only_no_simulation_no_writes')


def _home(root, job):
    return b._inside(root,Path('runs')/str(job['impact_scale'])/job['policy']/f"seed{job['seed']}")


def _job(args):
    root,c,base,frozen,count,job,hashes,execute = args
    home = _home(Path(root),job)
    if source_hashes()!=hashes:
        raise ValueError('Producer drift before cell')
    params = parameters(c,base,frozen,job) | dict(results_root=str(home/'simulation'))
    if execute:
        home.mkdir(parents=True)
        native,draws,funnel = d.observe(params)
        b._write(home/'effective_config.json',params)
        b._write(home/'native.json',{k:native[k].tolist() if hasattr(native[k],'tolist') else native[k] for k in NATIVE})
        shutil.copyfile(native['accounting']['path'],home/'ledger.json')
        shutil.copyfile(native['rng_protocol']['receipt_path'],home/'rng_receipt.json')
        b._write(home/'draws.json',draws)
        b._write(home/'funnel.json',funnel)
        b._write(home/'complete.json',dict(hashes={name:w.sha(home/name) for name in d.FILES}))
    # Shared indexed conservation, fee-schedule, cohort/population and funnel audit.
    rows,funnel,receipt,initial = a._read(home,params,c,count,job)
    native = json.loads((home/'native.json').read_text())
    for key in ['DEX_price','CEX_price']:
        if len(native[key])!=c['blocks'] or any(not math.isfinite(x) or x<=0 for x in native[key]):
            raise ValueError('Invalid retained price series')
    if source_hashes()!=hashes:
        raise ValueError('Producer drift during cell')
    return rows,funnel,receipt,initial,native


def statistics(rows, seeds):
    selected = [r for r in rows if r['estimator']=='analysis_window']
    cohorts = sorted({r['cohort'] for r in selected})
    index = {(r['cohort'],r['policy'],r['impact_scale'],r['seed']):r for r in selected}
    expected = {(k,p,q,s) for k in cohorts for p in POLICIES for q in SCALES for s in seeds}
    if not expected or set(index)!=expected or len(index)!=len(selected):
        raise ValueError('Incomplete/duplicate statistics seed matrix')
    summary,differences,paired = [],[],[]
    for cohort in cohorts:
        for policy in POLICIES:
            for seed in seeds:
                off,on = index[cohort,policy,0.,seed],index[cohort,policy,1.,seed]
                differences.append(dict(cohort=cohort,policy=policy,seed=seed,
                    contrast='impact_off_minus_on',**{m:off[m]-on[m] if off[m] is not None and on[m] is not None else None for m in METRICS}))
            for metric in METRICS:
                for scale in SCALES:
                    stat = b._stats([index[cohort,policy,scale,s][metric] for s in seeds])
                    summary.append(dict(cohort=cohort,policy=policy,impact_scale=scale,metric=metric,**stat,
                        MCSE=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None))
                stat = b._stats([r[metric] for r in differences if r['cohort']==cohort and r['policy']==policy])
                paired.append(dict(cohort=cohort,policy=policy,metric=metric,contrast='impact_off_minus_on',
                    n=stat['n'],available_pairs=stat['available'],status=stat['status'],ddof=1,
                    mean_difference=stat['mean'],SD_difference=stat['SD'],
                    MCSE_difference=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None))
    return summary,differences,paired


def _collect(root,c,frozen,base,count,hashes,execute):
    args = [(str(root),c,base,frozen,count,job,hashes,execute) for job in plan(c)]
    if c['workers']==1:
        results = [_job(arg) for arg in args]
    else:
        with ProcessPoolExecutor(max_workers=c['workers'],mp_context=multiprocessing.get_context('spawn'),initializer=parallel._worker_init) as pool:
            results = list(pool.map(_job,args))
    rows,funnels,initial = [],[],[]
    receipts = defaultdict(list)
    natives = {}
    for job,(new,funnel,receipt,conditions,native) in zip(plan(c),results):
        rows.extend(new)
        funnels.extend(funnel)
        initial.append(conditions)
        receipts[job['seed']].append(receipt)
        natives[job['policy'],job['impact_scale'],job['seed']] = native
    for group in receipts.values():
        for other in group[1:]:
            for domain in b.SHARED:
                if group[0]['domains'].get(domain)!=other['domains'].get(domain):
                    raise ValueError('Primitive RNG mismatch: '+domain)
    summary,differences,paired = statistics(rows,c['seeds'])
    prices = [dict(policy=p,seed=s,block=t,**{key+'_off_minus_on':
        natives[p,0.,s][key][t]-natives[p,1.,s][key][t] for key in ['DEX_price','CEX_price']})
        for p in POLICIES for s in c['seeds'] for t in range(c['blocks'])]
    tables = [('replicas.csv',rows),('summary.csv',summary),('per_seed_differences.csv',differences),
              ('paired.csv',paired),('arrival_funnel.csv',funnels),('initial_conditions.csv',initial),
              ('price_differences.csv',prices)]
    result = dict(contract=CONTRACT,scope=c['scope']+'_not_economic_closure',runs=len(args),
        accounting_verified=True,no_refit=True,SD_ddof=1,paired_n=len(c['seeds']),
        price_pairing='same_primitive_draws_not_equal_endogenous_prices')
    return tables,result


def verify(output, expected=None):
    root = Path(output).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    c = manifest['design']
    validate_design(c)
    hashes = source_hashes()
    if expected is not None and c!=expected:
        raise ValueError('Design mismatch')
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
    if set(root.glob('runs/*/*/seed*/complete.json'))!={_home(root,j)/'complete.json' for j in plan(c)}:
        raise ValueError('Run matrix mismatch')
    tables,result = _collect(root,c,frozen,base,count,hashes,False)
    for name,rows in tables:
        b._compare_csv(root/name,rows)
    if json.loads((root/'verification.json').read_text())!=result:
        raise ValueError('Verification mismatch')
    return result


def run(c, output):
    pre = preflight(c,output)
    frozen,base,count,historical = inputs(c)
    root = Path(output).resolve()
    root.mkdir(parents=True)
    for dirname,hashes in [('source_snapshot',pre['source_hashes']),('historical',historical['artifact_hashes'])]:
        for rel,digest in hashes.items():
            dest = root/dirname/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/rel,dest)
            if w.sha(dest)!=digest:
                raise ValueError('Snapshot drift: '+rel)
    b._write(root/'manifest.json',pre | dict(design=c,scope=c['scope'],
        git_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        git_dirty=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--untracked-files=no'],text=True)))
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
    result = preflight(c,args.output) if args.validate_only else verify(args.output,c) if args.verify else run(c,args.output)
    print(b._json(result))


if __name__=='__main__':
    main()
