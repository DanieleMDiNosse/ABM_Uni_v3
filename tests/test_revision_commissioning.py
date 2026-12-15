"""Tests for P1 12-worker resource commissioning and process-group supervision."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _commissioning_config(**overrides):
    base = dict(
        schema_version=1,
        contract='revision_feller_p1_commissioning_v1',
        source_scenario='configs/scenarios/jedc_revision_feller_v1.yml',
        blocks=40,
        start_block=10,
        workers=12,
        seeds=list(range(23001, 23013)),
    )
    return base | overrides


def test_profiles_match_exact_p1_specification():
    from scripts.analysis import revision_commissioning as comm
    from scripts.analysis import revision_design as design

    c = _commissioning_config()
    profiles = comm.commissioning_profiles(c)
    assert len(profiles) == 12
    assert [p['job']['seed'] for p in profiles] == list(range(23001, 23013))
    # Disjoint from production calibration and evaluation seeds
    prod = set(design.CALIBRATION_SEEDS + design.EVALUATION_SEEDS)
    assert not (set(c['seeds']) & prod)
    # Explicitly no A06b profile with static_100bps
    assert not any(
        p['job']['sensitivity'] != 'zero' and p['job']['policy'] == 'static_100bps'
        for p in profiles
    )
    # Verify exact coverage of the 12 required profiles
    summary = [
        (
            p['job']['model'],
            p['job']['policy'],
            p['job']['jit'],
            p['job']['sensitivity'],
            p['job']['passive_share'],
            p['job']['impact_scale'],
        )
        for p in profiles
    ]
    expected = [
        ('Model0', 'toxicity', 'off', 'zero', 1.0, 1.0),
        ('Model1', 'toxicity', 'off', 'zero', 0.5, 1.0),
        ('Model1', 'volatility_dex', 'off', 'zero', 0.5, 1.0),
        ('Model1', 'volatility_cex', 'off', 'zero', 0.5, 1.0),
        ('Model1', 'static_1bps', 'off', 'zero', 0.5, 1.0),
        ('Model1', 'static_100bps', 'off', 'zero', 0.5, 1.0),
        ('Model1', 'toxicity', 'on', 'zero', 0.5, 1.0),
        ('Model1', 'static_5bps', 'on', 'zero', 0.5, 1.0),
        ('Model1', 'toxicity', 'off', 'moderate', 0.5, 1.0),
        ('Model1', 'toxicity', 'off', 'strong', 0.5, 1.0),
        ('Model1', 'toxicity', 'off', 'zero', 0.2, 1.0),
        ('Model1', 'toxicity', 'off', 'zero', 0.5, 0.0),
    ]
    assert summary == expected
    # static_5bps is explicitly flagged as commissioning-only, not estimated matched
    jit_static = [p for p in profiles if p['job']['policy'] == 'static_5bps']
    assert len(jit_static) == 1
    assert jit_static[0]['commissioning_only_not_estimated_matched'] is True


@pytest.mark.parametrize(
    'bad',
    [
        dict(blocks=1501),
        dict(blocks=13000, start_block=3000),
        dict(blocks=1),
        dict(start_block=0),
        dict(start_block=40),
        dict(workers=0),
        dict(workers=13),
        dict(workers=True),
        dict(seeds=[21001] + list(range(23002, 23013))),
        dict(seeds=[22001] + list(range(23002, 23013))),
        dict(seeds=[23001] * 12),
        dict(seeds=list(range(23001, 23012))),
        dict(contract='wrong'),
        dict(schema_version=2),
        dict(extra_key=1),
    ],
)
def test_validate_rejects_malformed_or_production_configs(bad):
    from scripts.analysis import revision_commissioning as comm

    with pytest.raises(ValueError):
        comm.validate_config(_commissioning_config(**bad))


def test_disjoint_roots_guard(tmp_path):
    from scripts.analysis import revision_commissioning as comm

    out = tmp_path / 'out'
    with pytest.raises(ValueError):
        comm.assert_disjoint_roots(out, out)
    with pytest.raises(ValueError):
        comm.assert_disjoint_roots(out, out / 'telemetry')
    with pytest.raises(ValueError):
        comm.assert_disjoint_roots(out / 'sci', out)
    comm.assert_disjoint_roots(tmp_path / 'sci', tmp_path / 'tel')


def test_supervise_enforces_memory_disk_and_wall_guards_and_reaps_group(tmp_path):
    from scripts.analysis import revision_commissioning as comm

    # 1. Preflight memory floor refusal before spawning
    with pytest.raises(RuntimeError, match='headroom'):
        comm.supervise(
            [sys.executable, '-c', 'print("should_not_run")'],
            cwd=ROOT,
            output=tmp_path / 'preflight_mem',
            min_available_bytes=10 * 1024**3,
            min_disk_bytes=1,
            resource_probe=lambda: dict(
                mem_available_bytes=1024**3, swap_used_bytes=0, disk_free_bytes=100 * 1024**3
            ),
        )
    status = json.loads((tmp_path / 'preflight_mem' / 'status.json').read_text())
    assert status['status'] == 'failed'
    assert status['failure'] == 'preflight_resource_floor'
    assert status['child_pid'] is None

    # 2. Mid-run memory floor stop kills child + spawned descendant and leaves no orphans
    child_code = (
        'import subprocess, sys, time; '
        'p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]); '
        'print(p.pid, flush=True); time.sleep(60)'
    )
    calls = {'n': 0}

    def dropping_probe():
        calls['n'] += 1
        avail = 10 * 1024**3 if calls['n'] == 1 else 100 * 1024**2
        return dict(mem_available_bytes=avail, swap_used_bytes=0, disk_free_bytes=100 * 1024**3)

    res = comm.supervise(
        [sys.executable, '-c', child_code],
        cwd=ROOT,
        output=tmp_path / 'midrun_mem',
        sample_seconds=0.05,
        min_available_bytes=2 * 1024**3,
        min_disk_bytes=1,
        resource_probe=dropping_probe,
    )
    assert res['status'] == 'failed'
    assert res['failure'] == 'available_memory_floor'
    assert res['rss_caveat'] == 'summed_group_rss_may_double_count_shared_pages_not_pss_and_sampled_lower_bound'
    assert res['live_descendants_after_stop'] == 0

    # 3. Wall-time limit guard
    res_wall = comm.supervise(
        [sys.executable, '-c', 'import time; time.sleep(30)'],
        cwd=ROOT,
        output=tmp_path / 'wall_limit',
        sample_seconds=0.05,
        min_available_bytes=1,
        min_disk_bytes=1,
        max_wall_seconds=0.25,
    )
    assert res_wall['status'] == 'failed'
    assert res_wall['failure'] == 'wall_time_limit'
    assert res_wall['live_descendants_after_stop'] == 0

    # 3b. Disk-free floor guard mid-run
    disk_calls = {'n': 0}

    def dropping_disk():
        disk_calls['n'] += 1
        free = 100 * 1024**3 if disk_calls['n'] == 1 else 1024**3
        return dict(mem_available_bytes=10 * 1024**3, swap_used_bytes=0, disk_free_bytes=free)

    res_disk = comm.supervise(
        [sys.executable, '-c', 'import time; time.sleep(30)'],
        cwd=ROOT,
        output=tmp_path / 'disk_limit',
        sample_seconds=0.05,
        min_available_bytes=1,
        min_disk_bytes=20 * 1024**3,
        resource_probe=dropping_disk,
    )
    assert res_disk['status'] == 'failed'
    assert res_disk['failure'] == 'disk_free_floor'
    assert res_disk['live_descendants_after_stop'] == 0

    # 4. Normal completion records explicit thread environment and RSS telemetry
    env_probe_code = (
        'import os, json; '
        'keys = ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]; '
        'print(json.dumps({k: os.environ.get(k) for k in keys}))'
    )
    ok = comm.supervise(
        [sys.executable, '-c', env_probe_code],
        cwd=ROOT,
        output=tmp_path / 'ok_run',
        sample_seconds=0.05,
        min_available_bytes=1,
        min_disk_bytes=1,
        max_wall_seconds=30.0,
    )
    assert ok['status'] == 'completed'
    assert ok['exit_code'] == 0
    assert ok['failure'] is None
    assert ok['thread_env']['OPENBLAS_NUM_THREADS'] == '1'
    assert ok['thread_env']['NUMBA_NUM_THREADS'] == '1'
    logged = json.loads((tmp_path / 'ok_run' / 'child.log').read_text().strip())
    assert logged == {
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'NUMBA_NUM_THREADS': '1',
    }


def test_cli_defaults_enable_nonzero_resource_bounds():
    from scripts.analysis import revision_commissioning as comm

    parser = comm.build_parser()
    args = parser.parse_args(['suite', '--output', '/tmp/a', '--telemetry', '/tmp/b'])
    assert args.min_available_gib >= 2.0
    assert args.min_disk_gib >= 20.0
    assert args.max_wall_seconds > 0
    assert args.t40_blocks == 40
    assert args.t40_start == 10
    assert args.t1500_blocks == 1500
    assert args.t1500_start == 300
    assert args.workers == 12


def test_real_mini_commissioning_equivalence_resume_verify_and_suite(tmp_path):
    """End-to-end real simulation test at tiny T=3/4 verifying all P1 invariants."""
    from scripts.analysis import revision_commissioning as comm

    sci_root = tmp_path / 'scientific'
    tel_root = tmp_path / 'telemetry'
    report = comm.run_p1_suite(
        output_root=sci_root,
        telemetry_root=tel_root,
        t40_blocks=3,
        t40_start=1,
        t1500_blocks=4,
        t1500_start=1,
        workers=2,
        seeds=list(range(27001, 27013)),
        sample_seconds=0.1,
        min_available_bytes=1,
        min_disk_bytes=1,
        max_wall_seconds=600.0,
    )
    assert report['status'] == 'completed_verified'
    assert report['contract'] == 'revision_feller_p1_commissioning_v1'
    assert report['total_commissioning_trajectories'] == 36
    assert report['t40_serial_vs_parallel']['equal'] is True
    assert report['t40_serial_vs_parallel']['profiles_compared'] == 12
    assert report['t40_parallel_resume']['reused_unchanged_cells'] == 6
    assert report['t40_parallel_resume']['part1_completed'] == 6
    assert report['t40_parallel_resume']['final_completed'] == 12
    assert report['t40_serial_verify']['readonly_unchanged'] is True
    assert report['t40_parallel_verify']['readonly_unchanged'] is True
    assert report['t1500_verify']['readonly_unchanged'] is True
    assert report['t1500_resume_noop']['readonly_unchanged'] is True
    assert report['t1500_compute']['max_observed_group_processes'] >= 1
    assert report['limits']['not_economic_evidence'] is True
    assert report['limits']['no_linear_extrapolation_to_T13000'] is True
    assert report['limits']['p2_long_horizon_probe_still_required'] is True

    # Machine-readable artifacts written strictly under telemetry root
    assert (tel_root / 'commissioning_report.json').is_file()
    csv_path = tel_root / 'profile_resources.csv'
    assert csv_path.is_file()
    with csv_path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 12
    for row in rows:
        assert int(row['total_cell_bytes']) > 0
        assert int(row['ledger_bytes']) > 0
        assert int(row['native_bytes']) > 0
        assert int(row['funnel_bytes']) > 0
        assert int(row['draws_bytes']) > 0

    # Completion-order / reverse submission independence on T=3 bundle
    rev_root = tmp_path / 'reverse_bundle'
    c_rev = _commissioning_config(
        blocks=3, start_block=1, workers=2, seeds=list(range(27001, 27013))
    )
    comm.run_bundle(c_rev, rev_root, reverse_order=True)
    eq_rev = comm.compare_bundles(sci_root / 'bundles' / 't40_w1', rev_root)
    assert eq_rev['equal'] is True

    # Verify corrupting a raw file is rejected by verify_bundle and compare_bundles
    first_native = sorted((rev_root / 'runs').glob('*/attempt-*/native.json'))[0]
    first_native.write_text(first_native.read_text() + ' ')
    with pytest.raises(ValueError, match='hash'):
        comm.verify_bundle(rev_root, c_rev)


def test_p0_economic_and_legacy_files_unchanged():
    """Guardrail: v2 linear-verify / 24w upgrade must not touch core, simulator, or legacy drivers."""
    import hashlib

    allowed_v2 = {
        'scripts/analysis/revision_evidence.py',
        'scripts/analysis/revision_design.py',
        'scripts/analysis/revision_campaign.py',
        'tests/test_revision_evidence.py',
        'tests/test_revision_design.py',
        'tests/test_revision_campaign.py',
        'tests/test_revision_integration.py',
    }
    manifest_path = ROOT / 'abm_results/deployments/revision_drivers_20261118_v1/overlay_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    changed = [
        rel
        for rel, expected in manifest['files'].items()
        if rel not in allowed_v2 and hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected
    ]
    assert changed == []
