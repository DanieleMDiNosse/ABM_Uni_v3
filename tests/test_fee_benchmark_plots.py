"""A05 plots show the whole static frontier, not only the selected winner."""
import pytest

from scripts.analysis import plot_fee_benchmarks as plots


def test_curve_preserves_static_grid_and_separates_oracle_labels():
    rows = []
    for policy, fee, H in [('static_1bps', .0001, -2.), ('static_100bps', .01, 1.),
                           ('volatility_dex', .0002, -.5), ('toxicity', .0003, .1),
                           ('matched_toxicity', .00025, -.1)]:
        for metric, mean in [('H_y', H), ('mean_fee', fee), ('gross_input_value_y', 100.), ('smart_dex_share', .5)]:
            rows.append(dict(model='Model1', split='evaluation', policy=policy, cohort='ordinary',
                             metric=metric, mean=mean, SD=.1, n=3))
    fig = plots.curve_figure(rows, 'Model1')
    grid = [t for t in fig.data if t.name == 'Static grid' and t.yaxis == 'y']
    assert len(grid) == 1
    assert list(grid[0].x) == [1., 100.]
    assert list(grid[0].y) == [-2., 1.]
    assert list(grid[0].error_y.array) == [.1, .1]
    assert any('oracle' in t.name for t in fig.data)
    assert 'SD' in fig.layout.title.text
    assert fig.layout.meta['scope'] == 'pilot_not_final_economic_inference'


def test_missing_summary_metric_is_not_silently_plotted_as_zero():
    with pytest.raises(ValueError):
        plots.curve_figure([], 'Model1')
