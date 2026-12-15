"""Synthetic tables test statistical definitions, not empirical conclusions."""
from __future__ import annotations

import importlib

import pytest


def reports():
    return importlib.import_module('scripts.analysis.revision_reports')


def rows():
    return [dict(model='Model1', q=.5, policy=policy, sensitivity='zero', jit='off',
                 passive_share=.5, impact_scale=1., seed=seed, cohort='ordinary',
                 estimator='analysis_window', start_block=1, end_block_exclusive=3,
                 H_y=value, fee_flow_y=0., lvr_flow_residual_y=-value,
                 gross_input_value_y=0., smart_dex_share=None, mean_fee=.001)
            for policy, values in [('toxicity', [2., 6.]), ('matched_toxicity', [1., 3.])]
            for seed, value in zip([41, 42], values)]


def test_summary_sample_sd_not_block_pseudoreplication():
    result = reports().replica_statistics(rows(), [41, 42])
    picked = next(r for r in result if r['policy'] == 'toxicity' and r['metric'] == 'H_y')
    assert picked['n'] == 2
    assert picked['mean'] == 4.
    assert picked['SD'] == pytest.approx(8.**.5)
    assert picked['MCSE'] == pytest.approx(2.)
    assert picked['ddof'] == 1


def test_undefined_share_not_dropped_or_replaced_by_zero():
    result = reports().replica_statistics(rows(), [41, 42])
    picked = next(r for r in result if r['policy'] == 'toxicity' and r['metric'] == 'smart_dex_share')
    assert picked['mean'] is None and picked['SD'] is None
    assert picked['n'] == 2 and picked['available'] == 0


def test_paired_uncertainty_uses_within_seed_differences():
    result = reports().paired_statistics(rows(), [41, 42], 'policy', 'matched_toxicity', 'toxicity')
    picked = next(r for r in result if r['metric'] == 'H_y')
    assert picked['mean_difference'] == 2.
    assert picked['SD_difference'] == pytest.approx(2.**.5)
    assert picked['MCSE_difference'] == pytest.approx(1.)
    assert picked['contrast'] == 'toxicity_minus_matched_toxicity'


def test_missing_replica_is_error_not_complete_case_selection():
    with pytest.raises(ValueError, match='seed|replica|population'):
        reports().replica_statistics(rows()[:-1], [41, 42])
    with pytest.raises(ValueError, match='seed|replica|population'):
        reports().paired_statistics(rows()[:-1], [41, 42], 'policy', 'matched_toxicity', 'toxicity')


def test_duplicate_replica_is_error():
    with pytest.raises(ValueError, match='seed|replica|population'):
        reports().replica_statistics(rows()+rows()[:1], [41, 42])


def test_interaction_is_paired_difference_of_policy_effects():
    original = rows()
    modified = [r | {'jit': 'on', 'H_y': r['H_y'] + (2 if r['policy'] == 'toxicity' else 0)} for r in original]
    result = reports().interaction_statistics(original+modified, [41, 42], 'jit', 'off', 'on',
                                               'toxicity', 'matched_toxicity')
    picked = next(r for r in result if r['metric'] == 'H_y')
    assert picked['mean_difference'] == 2.
    assert picked['SD_difference'] == 0.
    assert picked['MCSE_difference'] == 0.
