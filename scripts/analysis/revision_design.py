"""Pure design and canonical simulation registry for the new Feller campaign.

Stage membership is metadata, never a simulation identity. The legacy ``pilot``
scope is used only by calibration_design as an explicit freeze_benchmarks API
adapter; it does not describe or authorize this campaign's execution scope.
No simulation, output creation, or historical benchmark lookup occurs here.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
from copy import deepcopy
from pathlib import Path

from core.utils import load_simulation_parameters
from scripts.analysis import benchmark_fees as b
from scripts.analysis.demand_mix import mix_rates
from scripts.run import simulate

CONTRACT = 'revision_feller_v1'
ROOT = Path(__file__).resolve().parents[2]
NATIVE = list(dict.fromkeys(b.NATIVE_KEYS + [
    'total_smart_router_swaps', 'total_noise_trader_swaps', 'total_jit_trades_executed',
    'noise_arrival_rate_series', 'DEX_price', 'CEX_price']))
MODELS = ['Model1', 'Model0']
DYNAMICS = ['volatility_dex', 'volatility_cex', 'toxicity']
STATIC_BPS = [1, 5, 10, 15, 30, 100]
SENSITIVITIES = {'zero': 0., 'moderate': math.log(2)/9, 'strong': math.log(10)/9}
CALIBRATION_SEEDS = [21001, 21002]
EVALUATION_SEEDS = list(range(22001, 22011))
FIELDS = {'schema_version', 'contract', 'scope', 'source_scenario', 'models',
          'dynamic_policies', 'static_bps', 'calibration_seeds', 'evaluation_seeds',
          'blocks', 'start_block', 'workers'}
JOB_FIELDS = {'split', 'model', 'q', 'policy', 'seed', 'sensitivity', 'jit',
              'passive_share', 'impact_scale'}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _scenario(c):
    """Resolve the source inside ROOT, including symlink containment."""
    rel = c['source_scenario']
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        raise ValueError('Require relative source scenario')
    path = (ROOT/rel).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
        raise ValueError('Source scenario must be a file inside ROOT')
    return path


def _check_base(base):
    for key in ['cex_heston_kappa', 'cex_heston_theta', 'cex_heston_sigma_v', 'cex_heston_v0']:
        if not _finite(base[key]) or base[key] <= 0:
            raise ValueError('Require finite positive Heston coefficient: '+key)
    ratio = 2*base['cex_heston_kappa']*base['cex_heston_theta']/base['cex_heston_sigma_v']**2
    if not math.isfinite(ratio) or ratio < 1:
        raise ValueError('Require Feller ratio >= 1')
    for key in ['cex_mu', 'cex_sigma', 'cex_heston_rho']:
        if not _finite(base[key]):
            raise ValueError('Require finite Heston coefficient: '+key)
    if not -1 <= base['cex_heston_rho'] <= 1 or base['cex_sigma'] < 0:
        raise ValueError('Invalid Heston rho or sigma')
    fixed = dict(cex_sigma_mode='heston', cex_heston_scheme='qe_m', cex_heston_substeps=128,
                 block_time=5, N_LP=100, initial_total_L=500000.)
    for key, value in fixed.items():
        if base[key] != value or isinstance(base[key], bool):
            raise ValueError('Require fixed Feller campaign scenario field: '+key)


def validate_design(c) -> Path:
    """Reject unknown fields and unauthorized horizon/seed combinations."""
    if (not isinstance(c, dict) or set(c) != FIELDS or type(c['schema_version']) is not int
            or c['schema_version'] != 1 or c['contract'] != CONTRACT):
        raise ValueError('Require exact versioned Feller design fields')
    if c['models'] != MODELS or c['dynamic_policies'] != DYNAMICS:
        raise ValueError('Require exact models and dynamic policies')
    if (not isinstance(c['static_bps'], list) or c['static_bps'] != STATIC_BPS
            or any(type(x) is not int for x in c['static_bps'])):
        raise ValueError('Require exact integer static grid')
    for key, count in [('calibration_seeds', 2), ('evaluation_seeds', 10)]:
        values = c[key]
        if (not isinstance(values, list) or len(values) != count
                or any(type(s) is not int or s < 0 for s in values) or len(set(values)) != count):
            raise ValueError('Require unique integer '+key)
    if set(c['calibration_seeds']) & set(c['evaluation_seeds']):
        raise ValueError('Calibration and evaluation seeds must be disjoint')
    if any(type(c[k]) is not int for k in ['blocks', 'start_block', 'workers']):
        raise ValueError('Require integer horizon/burn-in/workers')
    if c['scope'] == 'long_13000_3000_v1':
        if ((c['blocks'], c['start_block'], c['workers']) != (13000, 3000, 12)
                or c['calibration_seeds'] != CALIBRATION_SEEDS or c['evaluation_seeds'] != EVALUATION_SEEDS):
            raise ValueError('Require exact approved production horizon/workers/seeds')
    elif c['scope'] == 'long_13000_3000_v2_24w':
        if ((c['blocks'], c['start_block'], c['workers']) != (13000, 3000, 24)
                or c['calibration_seeds'] != CALIBRATION_SEEDS or c['evaluation_seeds'] != EVALUATION_SEEDS):
            raise ValueError('Require exact approved v2 24-worker production horizon/workers/seeds')
    elif c['scope'] == 'long_13000_3000_v2_32w':
        if ((c['blocks'], c['start_block'], c['workers']) != (13000, 3000, 32)
                or c['calibration_seeds'] != CALIBRATION_SEEDS or c['evaluation_seeds'] != EVALUATION_SEEDS):
            raise ValueError('Require exact approved v2 32-worker production horizon/workers/seeds')
    elif c['scope'] == 'technical_smoke':
        if (not 2 <= c['blocks'] <= 40 or not 1 <= c['start_block'] < c['blocks']
                or not 1 <= c['workers'] <= 32
                or set(c['calibration_seeds']+c['evaluation_seeds']) & set(CALIBRATION_SEEDS+EVALUATION_SEEDS)):
            raise ValueError('Require bounded technical horizon and non-production seeds')
    else:
        raise ValueError('Unsupported campaign scope')
    scenario = _scenario(c)
    _, base = load_simulation_parameters(scenario, simulate)
    _check_base(base)
    return scenario


def load_base(c):
    """Resolve real defaults and bootstrap population, as audit_accounting does.

    The bootstrap's literal num_seed_lps is read from the actual simulator AST,
    not inferred from a ledger or duplicated as a magic population constant.
    """
    scenario = validate_design(c)
    _, base = load_simulation_parameters(scenario, simulate)
    node = ast.parse(inspect.getsource(simulate))
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'bootstrap_initial_binomial_hill_sharded']
    if len(calls) != 1:
        raise ValueError('Unsupported bootstrap population contract')
    values = [ast.literal_eval(k.value) for k in calls[0].keywords if k.arg == 'num_seed_lps']
    if len(values) != 1 or type(values[0]) is not int or values[0] < 0:
        raise ValueError('Require literal nonnegative bootstrap population')
    return base, values[0]


def calibration_design(c):
    """Explicit legacy *calibration adapter*, NOT a campaign claimscope."""
    validate_design(c)
    result = {k: deepcopy(v) for k, v in c.items() if k not in {'contract', 'workers'}}
    result.update(scope='pilot', selection='mean_ordinary_H_y',
                  information_scope='separate_onchain_and_oracle')
    b.validate_design(result)
    return result


def _job(split, model, policy, seed, **kwargs):
    return dict(split=split, model=model, q=.5, policy=policy, seed=seed,
                sensitivity='zero', jit='off', passive_share=b.MODELS[model], impact_scale=1.) | kwargs


def calibration_jobs(c):
    validate_design(c)
    policies = [f'static_{bp}bps' for bp in STATIC_BPS] + DYNAMICS
    return [_job('calibration', m, p, s) for m in MODELS for p in policies for s in c['calibration_seeds']]


def _validate_frozen(frozen):
    if not isinstance(frozen, dict) or set(frozen) != set(MODELS):
        raise ValueError('Require newly frozen controls for both models')
    for model in MODELS:
        row = frozen[model]
        if (not isinstance(row, dict) or row.get('selected_static') not in [f'static_{bp}bps' for bp in STATIC_BPS]
                or not isinstance(row.get('matched_fees'), dict) or set(row['matched_fees']) != set(DYNAMICS)):
            raise ValueError('Incomplete or invalid frozen controls')
        if any(not _finite(f) or not 0 <= f < 1 for f in row['matched_fees'].values()):
            raise ValueError('Require finite matched fee in [0,1)')


def evaluation_memberships(c, frozen):
    """Enumerate analytical populations without attaching stages to jobs."""
    validate_design(c)
    _validate_frozen(frozen)
    memberships = {stage: [] for stage in ['A05-E', 'A06a', 'A06b', 'A07', 'A08', 'A09', 'A12']}

    def add(stage, models, policies, **dimensions):
        from itertools import product
        keys = list(dimensions)
        for model in models:
            ps = policies(model) if callable(policies) else policies
            for policy in ps:
                for values in product(*(dimensions[k] for k in keys)):
                    for seed in c['evaluation_seeds']:
                        memberships[stage].append(_job('evaluation', model, policy, seed, **dict(zip(keys, values))))

    matched = ['matched_'+p for p in DYNAMICS]
    pair = ['toxicity', 'matched_toxicity']
    add('A05-E', MODELS, [f'static_{bp}bps' for bp in STATIC_BPS]+DYNAMICS+matched)
    add('A06a', MODELS, lambda m: DYNAMICS+matched+[frozen[m]['selected_static']], q=[.25, .5, .75])
    add('A06b', ['Model1'], pair, sensitivity=list(SENSITIVITIES))
    add('A06b', ['Model1'], ['static_1bps'])
    add('A07', ['Model1'], pair+['static_100bps'], jit=['off', 'on'])
    add('A08', ['Model1'], pair, passive_share=[.8, .6, .5, .4, .2])
    add('A09', ['Model1'], pair, impact_scale=[1., 0.])
    add('A12', ['Model1'], ['matched_toxicity']+DYNAMICS)
    return memberships


def _check_job(job):
    if not isinstance(job, dict) or set(job) != JOB_FIELDS:
        raise ValueError('Require exact canonical job fields (no stage)')
    if any(not isinstance(job[k], str) for k in ['split', 'model', 'policy', 'sensitivity', 'jit']):
        raise ValueError('Require string job labels')
    policies = [f'static_{bp}bps' for bp in STATIC_BPS]+DYNAMICS+['matched_'+p for p in DYNAMICS]
    if (job['split'] not in ['calibration', 'evaluation'] or job['model'] not in MODELS
            or job['policy'] not in policies or type(job['seed']) is not int or job['seed'] < 0
            or job['sensitivity'] not in SENSITIVITIES or job['jit'] not in ['off', 'on']):
        raise ValueError('Invalid canonical job labels or seed')
    for key, allowed in [('q', [.25, .5, .75]), ('passive_share', [1., .8, .6, .5, .4, .2]),
                         ('impact_scale', [0., 1.])]:
        if not _finite(job[key]) or job[key] not in allowed:
            raise ValueError('Invalid canonical job dimension: '+key)


def job_id(job):
    """SHA256 of canonical JSON; policy labels deliberately remain identities."""
    _check_job(job)
    return hashlib.sha256(json.dumps(job, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def unique_jobs(memberships):
    """Return digest-sorted jobs, independent of stage or input ordering."""
    jobs = {}
    for members in memberships.values():
        for job in members:
            jobs[job_id(job)] = deepcopy(job)
    return [jobs[key] for key in sorted(jobs)]


def parameters(c, base, job, frozen):
    """Complete simulate inputs; runner alone owns results_root assignment."""
    validate_design(c)
    _check_job(job)
    if job['seed'] not in c[job['split']+'_seeds']:
        raise ValueError('Job seed outside its declared split')
    policy = job['policy']
    if policy.startswith('static_'):
        overrides = b.static_overrides(int(policy[7:-3]))
    elif policy.startswith('matched_'):
        _validate_frozen(frozen)
        fee = frozen[job['model']]['matched_fees'][policy[8:]]
        overrides = dict(fee_mode='static', f0=fee, f_min=fee, f_max=fee)
    else:
        overrides = dict(fee_mode=policy)
    overrides.update(config_name='jedc_revision_feller_v1', record_keys=list(NATIVE),
                     passive_lp_share=job['passive_share'], external_impact_scale=job['impact_scale'],
                     noise_fee_kappa=SENSITIVITIES[job['sensitivity']],
                     p_jit=1. if job['jit'] == 'on' else 0., N_jit=3 if job['jit'] == 'on' else 0,
                     liquidity_perc_jit=.9, jit_flash_loan_fee=.0001, flash_loan_fee=.0001)
    result = b._run_params(deepcopy(base) | mix_rates(job['q'], .32), c, job['model'], job['seed'], overrides)
    result.pop('results_root', None)
    return result
