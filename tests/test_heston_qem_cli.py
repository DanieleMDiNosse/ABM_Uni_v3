"""Real YAML/CLI contract for the opt-in numerical scheme and its provenance."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_qem_cli_records_effective_scheme_and_exact_source_hashes(tmp_path):
    config = yaml.safe_load((ROOT/'configs/scenarios/section4_microstructure_model0_static.yml').read_text())
    config['simulate'].update(config_name='qe_cli_test', T=2, skip_step=0, N_LP=2,
                              initial_binom_N=20, cex_heston_scheme='qe_m', cex_heston_substeps=4)
    path = tmp_path/'qe_cli_test.yml'
    path.write_text(yaml.safe_dump(config))
    env = os.environ | {'PYTHONPATH': str(ROOT)}
    result = subprocess.run([sys.executable, '-m', 'scripts.run', '--config', str(path)],
                            cwd=tmp_path, env=env, text=True, capture_output=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    folders = list((tmp_path/'abm_results/scenarios/qe_cli_test/runs').iterdir())
    assert len(folders) == 1
    metadata = json.loads((folders[0]/'metadata.json').read_text())
    assert metadata['simulate_params']['cex_heston_scheme'] == 'qe_m'
    assert metadata['simulate_params']['cex_heston_substeps'] == 4
    identity = metadata['reference_process']
    assert identity['scheme'] == 'qe_m'
    assert identity['substeps_per_second'] == 4
    for rel, digest in identity['source_sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() == digest
    assert (folders[0]/'summary.csv').is_file()


def test_indexed_cli_records_effective_protocol_and_trace(tmp_path):
    config = yaml.safe_load((ROOT/'configs/scenarios/jedc_revision_A01b_qem_pilot.yml').read_text())
    config['simulate'].update(config_name='rng_cli_test', T=2, rng_protocol='indexed_v1', rng_trace=True)
    path = tmp_path/'rng_cli_test.yml'
    path.write_text(yaml.safe_dump(config))
    result = subprocess.run([sys.executable, '-m', 'scripts.run', '--config', str(path)],
                            cwd=tmp_path, env=os.environ | {'PYTHONPATH': str(ROOT)},
                            text=True, capture_output=True, timeout=45)
    assert result.returncode == 0, result.stdout+result.stderr
    folder, = (tmp_path/'abm_results/scenarios/rng_cli_test/runs').iterdir()
    metadata = json.loads((folder/'metadata.json').read_text())
    receipt = metadata['rng_protocol']
    assert receipt['protocol'] == 'indexed_v1'
    assert Path(receipt['trace_path']).is_file()
    assert json.loads(Path(receipt['receipt_path']).read_text()) == receipt
    assert metadata['simulate_params']['rng_protocol'] == 'indexed_v1'


@pytest.mark.parametrize('settings', [{'rng_protocol': 'bad'}, {'rng_trace': 1},
                                     {'rng_protocol': 'legacy', 'rng_trace': True}])
def test_invalid_cli_rng_is_rejected_before_any_artifact(tmp_path, settings):
    config = yaml.safe_load((ROOT/'configs/scenarios/jedc_revision_A01b_qem_pilot.yml').read_text())
    config['simulate'].update(T=1, **settings)
    path = tmp_path/'invalid_rng.yml'
    path.write_text(yaml.safe_dump(config))
    result = subprocess.run([sys.executable, '-m', 'scripts.run', '--config', str(path)],
                            cwd=tmp_path, env=os.environ | {'PYTHONPATH': str(ROOT)},
                            text=True, capture_output=True, timeout=45)
    assert result.returncode != 0
    assert not (tmp_path/'abm_results').exists()
