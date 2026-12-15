"""Bounded end-to-end execution with real Heston/LP mechanics, never a long run."""
from __future__ import annotations

import json

import pytest
import yaml

from scripts.analysis import revision_campaign as campaign
from scripts.analysis import revision_design as design


def technical(workers=1):
    c = yaml.safe_load((design.ROOT/'configs/experiments/jedc_revision_feller_v1.yml').read_text())
    return c | dict(scope='technical_smoke', blocks=2, start_block=1, workers=workers,
                    calibration_seeds=[25001, 25002], evaluation_seeds=list(range(25101, 25111)))


def inventory(root):
    return {str(p.relative_to(root)): (campaign.sha(p), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


def test_canonical_ids_match_across_registry_and_storage():
    assert all(campaign.digest(job) == design.job_id(job) for job in design.calibration_jobs(technical()))


def test_read_only_preflight_and_long_execution_guard(tmp_path):
    c = yaml.safe_load((design.ROOT/'configs/experiments/jedc_revision_feller_v1.yml').read_text())
    output = tmp_path/'not_created'
    result = campaign.preflight(c, output)
    assert not output.exists()
    assert result['calibration_runs'] == 36
    assert result['evaluation_unique_runs'] == 690
    assert result['total_unique_runs'] == 726
    assert result['memberships'] == 1006
    assert result['feller_ratio'] == pytest.approx(1.1)
    with pytest.raises(PermissionError, match='allow-long'):
        campaign.run(c, output, stage='calibration')
    assert not output.exists()


def test_real_calibration_identical_at_one_and_twelve_workers(tmp_path):
    serial, parallel = tmp_path/'serial', tmp_path/'parallel'
    one, twelve = technical(1), technical(12)
    campaign.run(one, serial, stage='calibration')
    campaign.run(twelve, parallel, stage='calibration')
    assert json.loads((serial/'benchmarks_frozen.json').read_text()) == json.loads(
        (parallel/'benchmarks_frozen.json').read_text())
    for path in (serial/'reports'/'A05-C').glob('*.csv'):
        assert path.read_bytes() == (parallel/'reports'/'A05-C'/path.name).read_bytes()
    before = inventory(parallel)
    campaign.verify(parallel, twelve, stage='calibration')
    assert inventory(parallel) == before


def test_partial_calibration_resume_freeze_and_read_only_verify(tmp_path):
    c = technical()
    output = tmp_path/'campaign'
    result = campaign.run(c, output, stage='calibration', max_new_runs=2)
    assert result['state'] == 'partial_calibration_no_freeze'
    assert len(list(output.glob('runs/*/complete.json'))) == 2
    assert not (output/'benchmarks_frozen.json').exists()
    with pytest.raises(ValueError, match='frozen|calibration'):
        campaign.run(c, output, stage='A05-E', resume=True)
    preserved = {str(p.relative_to(output)): (p.read_bytes(), p.stat().st_mtime_ns)
                 for p in output.glob('runs/*/complete.json')}
    result = campaign.run(c, output, stage='calibration', resume=True)
    assert result['state'] == 'complete_requested_stage'
    assert result['calibration_verified'] == 36
    for rel, (data, modified) in preserved.items():
        assert (output/rel).read_bytes() == data
        assert (output/rel).stat().st_mtime_ns == modified
    frozen = json.loads((output/'benchmarks_frozen.json').read_text())
    assert set(frozen) == {'Model0', 'Model1'}
    before = inventory(output)
    assert campaign.verify(output, c, stage='calibration') == result
    assert inventory(output) == before
    assert campaign.run(c, output, stage='calibration', resume=True, max_new_runs=0) == result
    assert inventory(output) == before
    with pytest.raises(FileExistsError):
        campaign.run(c, output, stage='calibration')
    with pytest.raises(ValueError, match='identity'):
        campaign.run(c | dict(blocks=3), output, stage='calibration', resume=True)


@pytest.fixture(scope='module')
def complete_campaign(tmp_path_factory):
    output = tmp_path_factory.mktemp('revision-real')/'campaign'
    c = technical()
    result = campaign.run(c, output)
    assert result['state'] == 'complete_requested_stage'
    return output, c, result


def test_real_full_matrix_covers_every_family_and_ten_seed_support(complete_campaign):
    import csv
    output, c, result = complete_campaign
    assert result['total_unique_expected'] == 726
    assert len(list(output.glob('runs/*/complete.json'))) == 726
    assert set(result['completed_reports']) == {'A05-C', 'A05-E', 'A06a', 'A06b', 'A07', 'A08', 'A09', 'A12'}
    expected = {'A05-C': 36, 'A05-E': 240, 'A06a': 420, 'A06b': 70, 'A07': 60, 'A08': 100, 'A09': 40, 'A12': 40}
    ids = {}
    for stage, count in expected.items():
        path = output/'reports'/stage
        with (path/'membership.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count
        ids[stage] = {r['canonical_run_id'] for r in rows}
        with (path/'summary.csv').open() as stream:
            summary = list(csv.DictReader(stream))
        assert summary
        assert {int(r['n']) for r in summary} == {2 if stage == 'A05-C' else 10}
        if stage == 'A06b':
            assert 'static_100bps' not in {r['policy'] for r in rows}
    assert ids['A12'] <= ids['A05-E']
    before = inventory(output)
    assert campaign.verify(output, c) == result
    assert inventory(output) == before


def test_corrupt_summary_is_rejected_without_repair(complete_campaign):
    output, c, _ = complete_campaign
    path = output/'reports'/'A12'/'summary.csv'
    original = path.read_bytes()
    try:
        path.write_bytes(original+b'corruption\n')
        with pytest.raises(ValueError, match='table changed'):
            campaign.verify(output, c, stage='A12')
        assert path.read_bytes() == original+b'corruption\n'
    finally:
        path.write_bytes(original)


@pytest.mark.parametrize('field', ['calibration_verified', 'evaluation_unique_expected',
                                   'total_unique_expected', 'frozen_before_evaluation'])
def test_verify_rejects_corrupt_completion_claims(calibration_campaign, field):
    output, c = calibration_campaign
    path = output/'completion_calibration.json'
    original = path.read_bytes()
    try:
        changed = json.loads(original)
        changed[field] = None
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match='Completion receipt'):
            campaign.verify(output, c, stage='calibration')
    finally:
        path.write_bytes(original)


@pytest.fixture(scope='module')
def calibration_campaign(tmp_path_factory):
    output = tmp_path_factory.mktemp('revision-calibration')/'campaign'
    c = technical()
    campaign.run(c, output, stage='calibration')
    return output, c
