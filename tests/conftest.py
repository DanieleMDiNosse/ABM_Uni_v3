"""Pytest configuration.

This project is intentionally runnable without requiring `pip install -e .`.
To keep tests importable from a clean checkout, ensure the repo root is on
`sys.path` so imports like `import core` work under pytest.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest


def _ensure_repo_root_on_path() -> None:
    """Prepend the repository root to `sys.path`.

    Notes
    -----
    - Pytest's import mechanics can vary across versions / import modes.
    - Keeping this in a single place avoids sprinkling `sys.path` hacks across tests.
    """

    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


_ensure_repo_root_on_path()


_A06_BASELINE = (
    'abm_results/scenarios/jedc_revision_A05_benchmarks/'
    'long_13000_3000_parallel8_v1'
)


@pytest.fixture(scope='session')
def _a06_current_source_bundle():
    """Real, bounded A05 data for A06 tests, never an empirical campaign closure.

    Keep the approved long-design relative path, but only inside scratch. Run the
    actual driver against the checkout before rebinding ROOT: its git provenance
    and every frozen source hash then describe the code that really produced data.
    """
    from scripts.analysis import benchmark_fees as b
    from scripts.analysis import demand_mix as d

    checkout = b.ROOT
    c = dict(
        schema_version=1,
        source_scenario='configs/scenarios/jedc_revision_A05_benchmark_pilot.yml',
        models=['Model1', 'Model0'],
        dynamic_policies=['volatility_dex', 'volatility_cex', 'toxicity'],
        static_bps=[100], calibration_seeds=[610, 611],
        evaluation_seeds=[710, 711, 712], blocks=3, start_block=1,
        selection='mean_ordinary_H_y',
        information_scope='separate_onchain_and_oracle', scope='pilot',
    )
    with tempfile.TemporaryDirectory(prefix='a06-test-baseline-', dir=os.environ.get('TMPDIR')) as home:
        sandbox = Path(home)
        origin = sandbox/_A06_BASELINE
        result = b.run_benchmark(c, origin)
        assert b.verify_benchmark(origin, expected_design=c) == result
        assert result['runs_verified'] == 58
        assert result['scope'] == 'pilot_not_final_economic_inference'

        # Copy only the required scientific files, not historical result trees.
        sources = b._sources(c) | d._sources({'baseline': str(origin)})
        for rel in sources:
            dest = sandbox/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkout/rel, dest)

        # These are test-only attestations over real mini-run artifacts. The
        # production loader requires the state token, not a claim that a paper
        # campaign has been scientifically closed.
        fixture_scope = 'unit_integration_fixture_only_not_empirical_A05_closure'
        readback_path = origin.parent/'execution_parallel8_20261031_v1/completed_parent_readback.json'
        readback_path.parent.mkdir()
        b._write(readback_path, dict(
            fixture_scope=fixture_scope,
            verification=result,
            scientific_bundle_manifest_sha256=b._hash(origin/'manifest.json'),
            artifact_hashes={name: b._hash(origin/name) for name in
                            ['benchmarks_frozen.json', 'replicas.csv', 'verification.json']},
        ))
        closure_path = origin.parent/'execution_A05_closure_v1/closure.json'
        closure_path.parent.mkdir()
        b._write(closure_path, dict(
            fixture_scope=fixture_scope,
            state='A05_closed_scoped_joint_PnL_DEX_share',
            scientific_bundle_manifest_sha256=b._hash(origin/'manifest.json'),
            readback_sha256=b._hash(readback_path),
        ))
        yield sandbox, origin


@pytest.fixture
def a06_baseline(_a06_current_source_bundle, monkeypatch):
    """Bind only this test to the isolated, current-source scientific bundle."""
    from scripts.analysis import benchmark_fees as b
    from scripts.analysis import demand_mix as d

    sandbox, origin = _a06_current_source_bundle
    monkeypatch.setattr(b, 'ROOT', sandbox)
    frozen, _, _ = d.baseline_inputs(origin)
    assert set(frozen) == {'Model1', 'Model0'}
    assert all(value['selected_static'] == 'static_100bps' for value in frozen.values())
    return origin

