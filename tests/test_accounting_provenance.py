"""A04 provenance must bind resolved defaults and configured populations."""
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from core.accounting import replica_rows, write_replica_csv
from scripts.analysis import audit_accounting


@pytest.fixture(scope='module')
def bundle(tmp_path_factory):
    c = dict(schema_version=1, source_scenario='configs/scenarios/jedc_revision_A04_accounting_pilot.yml',
             seeds=[10], policies=['static'], protocols=['legacy', 'indexed_v1'], blocks=3, start_block=1)
    path = tmp_path_factory.mktemp('a04_provenance')/'bundle'
    audit_accounting.run_audit(c, path)
    return c, path


def rehash(output, manifest, *paths):
    for path in paths:
        manifest['artifact_hashes'][str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(manifest))


@pytest.mark.parametrize('field,value', [('cex_heston_theta_schedule', [.0001]),
                                         ('asymmetric_fee_slope', .7), ('unexpected_parameter', 5)])
def test_rehashed_resolved_default_or_extra_parameter_is_rejected(tmp_path, bundle, field, value):
    c, source = bundle
    output = tmp_path/'copy'
    shutil.copytree(source, output)
    m = json.loads((output/'manifest.json').read_text())
    path = output/m['runs'][0]['config']
    params = yaml.safe_load(path.read_text())
    params[field] = value
    path.write_text(yaml.safe_dump(params))
    rehash(output, m, path)
    with pytest.raises(ValueError, match='configuration'):
        audit_accounting.verify_audit(output, expected_design=c)


@pytest.mark.parametrize('cohort', ['active', 'passive', 'seed', 'jit'])
def test_rehashed_cohort_population_cannot_self_certify(tmp_path, bundle, cohort):
    c, source = bundle
    output = tmp_path/'copy'
    shutil.copytree(source, output)
    m = json.loads((output/'manifest.json').read_text())
    path = output/m['runs'][0]['ledger']
    data = json.loads(path.read_text())
    for row in data['snapshots']:
        if row['cohort'] == cohort:
            row['agents'] += 1
    path.write_text(json.dumps(data))
    rows = []
    for run in m['runs']:
        ledger = json.loads((output/run['ledger']).read_text())
        rows.extend(r | dict(run=run['run'], fee_mode=run['policy'], rng_protocol=run['protocol'])
                    for r in replica_rows(ledger, c['start_block']))
    table = output/'replicas.csv'
    table.unlink()
    write_replica_csv(table, rows)
    rehash(output, m, path, table)
    with pytest.raises(ValueError, match='population'):
        audit_accounting.verify_audit(output, expected_design=c)


def test_offline_defaults_come_from_frozen_signature_not_live_function(bundle, monkeypatch):
    c, output = bundle
    monkeypatch.setattr(audit_accounting, 'simulate', lambda unrelated_default=42: None)
    assert audit_accounting.verify_audit(output, expected_design=c)['runs_verified'] == 2


def test_frozen_resolution_matches_loader_for_explicit_null_fee_mode(tmp_path, bundle):
    c, source = bundle
    output = tmp_path/'copy'
    shutil.copytree(source, output)
    path = output/'source_snapshot'/c['source_scenario']
    config = yaml.safe_load(path.read_text())
    config['fee_mode'] = 'static'
    config['simulate']['fee_mode'] = None
    path.write_text(yaml.safe_dump(config))
    _, expected = audit_accounting.load_simulation_parameters(path, simulate_func=audit_accounting.simulate)
    actual, _ = audit_accounting._frozen_base(output, c['source_scenario'])
    assert actual == expected


def test_exported_sd_overflow_cannot_be_certified():
    rows = [dict(rng_protocol='legacy', fee_mode='static', cohort='active',
                 estimator='lifetime_final', H_y=1e308)]*2
    with pytest.raises(ValueError, match='finite'):
        audit_accounting._sd_rows(rows)


@pytest.mark.parametrize('n,share,n_jit,p_jit,liquidity', [
    (3, .5, 0, 1., .5), (1, 0., 1, 0., .5), (3, 1., 2, 1., 0.),
    (3, .5, 2, 1., .5), (0, .5, 0, 0., .5),
])
def test_population_rule_matches_actual_scheduler_edges(tmp_path, bundle, n, share, n_jit, p_jit, liquidity):
    c, output = bundle
    base, seeds = audit_accounting._frozen_base(output, c['source_scenario'])
    params: dict[str, Any] = base | dict(N_LP=n, passive_lp_share=share, N_jit=n_jit, p_jit=p_jit,
                         liquidity_perc_jit=liquidity, T=3, cex_heston_substeps=4,
                         results_root=tmp_path, visualize=False, verbose=False, accounting_trace=True)
    native = audit_accounting.simulate(**params)
    data = json.loads(Path(native['accounting']['path']).read_text())
    audit_accounting._check_population(data, params, seeds)
