"""User contract: PnL dispersion is sample SD, not uncertainty of the mean."""
import numpy as np
import pytest

from scripts.analysis.pnl_heatmap import pnl_summary_table


def test_pnl_heatmap_reports_sample_sd_and_provenance():
    fig = pnl_summary_table({'Model1 — static': [{'lp_pnl_active': x} for x in [1., 3., 5.]]},
                            cohorts=['Active LP'])
    assert fig.layout.annotations[0].text == '+3.0<br>±2.0'
    assert fig.layout.meta['dispersion'] == 'SD'
    assert fig.layout.meta['ddof'] == 1
    assert fig.layout.meta['estimator'] == 'lifetime_final'
    assert fig.data[0].customdata[0][0][0] == 3


def test_one_replica_has_undefined_not_zero_sd():
    fig = pnl_summary_table({'Model1 — static': [{'lp_pnl_active': 4.}]}, cohorts=['Active LP'])
    assert 'SD n/a' in fig.layout.annotations[0].text


def test_empty_pnl_cell_is_explicitly_missing():
    fig = pnl_summary_table({'Model1 — static': []}, cohorts=['Active LP'])
    assert fig.layout.annotations[0].text == ''
    assert np.isnan(fig.data[0].z[0][0])


@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_nonfinite_pnl_is_rejected_rather_than_silently_counted(value):
    with pytest.raises(ValueError, match='finite'):
        pnl_summary_table({'Model1 — static': [{'lp_pnl_active': value}]}, cohorts=['Active LP'])


def test_finite_input_overflow_is_not_presented_as_undefined_sample_sd():
    with pytest.raises(ValueError, match='finite'):
        pnl_summary_table({'Model1 — static': [{'lp_pnl_active': 1e308}]*2}, cohorts=['Active LP'])
