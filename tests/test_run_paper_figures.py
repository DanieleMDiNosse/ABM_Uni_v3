import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

from scripts.analysis import run_paper_figures


def _write_base_config(path: Path) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "simulate": {
                    "config_name": "base_model0",
                    "fee_mode": "toxicity",
                    "fee_use_ewma": True,
                    "passive_lp_share": 1.0,
                    "p_jit": 0.0,
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def test_scenario_params_can_disable_fee_ewma_for_cross_scenario_runs() -> None:
    params = run_paper_figures._scenario_params(
        {"fee_use_ewma": True, "other": 1},
        "Model2",
        "toxicity",
        fee_use_ewma=False,
    )

    assert params["fee_mode"] == "toxicity"
    assert params["passive_lp_share"] == 0.5
    assert params["p_jit"] == 1
    assert params["fee_use_ewma"] is False


def test_scenario_params_give_linear_asymmetric_a_nonzero_default_slope() -> None:
    params = run_paper_figures._scenario_params(
        {"fee_use_ewma": True, "other": 1, "asymmetric_fee_slope": 0.0},
        "Model1",
        "linear_asymmetric",
    )

    assert params["fee_mode"] == "linear_asymmetric"
    assert params["asymmetric_fee_slope"] > 0.0


def test_scenario_params_preserve_explicit_linear_asymmetric_slope() -> None:
    params = run_paper_figures._scenario_params(
        {"asymmetric_fee_slope": 0.25},
        "Model1",
        "linear_asymmetric",
    )

    assert params["asymmetric_fee_slope"] == 0.25


def test_model2_blocksize_config_can_disable_fee_ewma(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    _write_base_config(base_config)

    generated = run_paper_figures._write_model2_blocksize_config(
        base_config,
        "linear_asymmetric",
        tmp_path / "generated",
        fee_use_ewma=False,
    )

    data = yaml.safe_load(generated.read_text(encoding="utf-8"))
    assert data["fee_mode"] == "linear_asymmetric"
    assert data["simulate"]["config_name"] == "model2_linear_asym"
    assert data["simulate"]["fee_mode"] == "linear_asymmetric"
    assert data["simulate"]["passive_lp_share"] == 0.5
    assert data["simulate"]["p_jit"] == 1
    assert data["simulate"]["fee_use_ewma"] is False
    assert data["simulate"]["asymmetric_fee_slope"] > 0.0


def test_model2_blocksize_config_preserves_explicit_linear_asymmetric_slope(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    _write_base_config(base_config)
    data = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    data["simulate"]["asymmetric_fee_slope"] = 0.25
    base_config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    generated = run_paper_figures._write_model2_blocksize_config(
        base_config,
        "linear_asymmetric",
        tmp_path / "generated",
    )

    data = yaml.safe_load(generated.read_text(encoding="utf-8"))
    assert data["simulate"]["asymmetric_fee_slope"] == 0.25


def test_fee_override_config_can_disable_ewma_for_microstructure_diagnostics(tmp_path: Path) -> None:
    base_config = tmp_path / "toxicity.yml"
    _write_base_config(base_config)

    generated = run_paper_figures._write_fee_override_config(
        base_config,
        tmp_path / "generated" / "toxicity_no_ewma.yml",
        fee_use_ewma=False,
    )

    data = yaml.safe_load(generated.read_text(encoding="utf-8"))
    assert data["simulate"]["fee_mode"] == "toxicity"
    assert data["simulate"]["fee_use_ewma"] is False


@pytest.mark.parametrize('trace_enabled', [False, True])
def test_real_figure_runner_retains_indexed_receipts_after_scenario_context(tmp_path, monkeypatch, trace_enabled):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root/'configs/scenarios/jedc_revision_A02_rng_pilot.yml').read_text())
    config['simulate'].update(T=2, rng_trace=trace_enabled, cex_heston_substeps=4)
    path = tmp_path/'scenario.yml'
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, 'argv', ['run_paper_figures', '--config', str(path), '--runs', '1',
                                     '--models', 'Model0', '--fee-modes', 'static', '--max-workers', '1',
                                     '--seed-base', '10', '--skip', '0', '--skip-microstructure', '--skip-blocksize',
                                     '--output-dir', str(tmp_path/'figures'), '--image-dir', str(tmp_path/'images'),
                                     '--table-dir', str(tmp_path/'tables')])
    # Exercise the real process-pool and parent lifecycle, not image rendering.
    monkeypatch.setattr(run_paper_figures, 'save_figure', lambda *args, **kwargs: None)
    for name in ['volatility_binned_analysis_from_artifacts', 'pnl_summary_table',
                 'dex_share_barplot', 'fee_value_barplot', 'mean_fee_barplot']:
        monkeypatch.setattr(run_paper_figures, name, lambda *args, **kwargs: None)
    run_paper_figures.main()
    manifests = list((tmp_path/'figures/rng_inputs').rglob('rng_manifest.json'))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    assert manifest['rng_protocol'] == 'indexed_v1'
    assert len(manifest['rng_receipts']) == 1
    receipt = manifest['rng_receipts'][0]
    assert json.loads(Path(receipt['receipt_path']).read_text()) == receipt
    assert (receipt['trace_path'] is not None) == trace_enabled
    if trace_enabled:
        assert Path(receipt['trace_path']).is_file()
    for rel, sha in manifest['artifact_sha256'].items():
        assert hashlib.sha256((manifests[0].parent/rel).read_bytes()).hexdigest() == sha
