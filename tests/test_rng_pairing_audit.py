"""A short real audit must verify inputs, never just equal output labels."""
import json
from pathlib import Path

import pytest

from scripts.analysis import audit_rng_pairing as audit

ROOT = Path(__file__).resolve().parents[1]


def design():
    return {'schema_version': 1, 'source_scenario': 'configs/scenarios/jedc_revision_A02_rng_pilot.yml',
            'seeds': [10, 11], 'policies': ['static', 'volatility_cex'], 'blocks': 3}


def test_real_small_rng_audit_verifies_traces_and_legacy_misalignment(tmp_path):
    result = audit.run_audit(design(), tmp_path/'audit')
    assert result['paired_policy_seed_runs'] == 4
    assert result['shared_exogenous_inputs_identical'] is True
    assert result['conditional_common_draws_identical'] is True
    assert result['trace_rows_verified'] > 100
    assert (tmp_path/'audit/summary.csv').is_file()
    assert audit.verify_audit(tmp_path/'audit')['shared_exogenous_inputs_identical'] is True
    with pytest.raises(FileExistsError):
        audit.run_audit(design(), tmp_path/'audit')
    manifest = json.loads((tmp_path/'audit/manifest.json').read_text())
    trace = tmp_path/'audit'/manifest['indexed_runs'][0]['trace']
    trace.write_text(trace.read_text()+'\n')
    with pytest.raises(ValueError, match='hash'):
        audit.verify_audit(tmp_path/'audit')


@pytest.mark.parametrize('field,value', [('seeds', [True]), ('seeds', [1, 1]),
                                        ('blocks', 0), ('policies', ['static', 'invented'])])
def test_rng_audit_invalid_design_creates_nothing(tmp_path, field, value):
    c = design() | {field: value}
    with pytest.raises(ValueError):
        audit.run_audit(c, tmp_path/'absent')
    assert not (tmp_path/'absent').exists()
