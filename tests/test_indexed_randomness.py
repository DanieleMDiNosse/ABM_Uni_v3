"""Event-indexed randomness must not depend on consumption or list membership."""
import copy

import numpy as np
import pytest


def test_draw_address_is_idempotent_and_isolated_from_extra_draws():
    from core.randomness import IndexedRandomness

    a, b = IndexedRandomness(42, trace=True), IndexedRandomness(42, trace=True)
    before = copy.deepcopy(np.random.get_state())
    expected = a.draw('market', (7, 0), 'normal', size=2)
    b.draw('unrelated', (1,), 'normal', size=1000)
    np.testing.assert_array_equal(expected, b.draw('market', (7, 0), 'normal', size=2))
    np.testing.assert_array_equal(expected, b.draw('market', (7, 0), 'normal', size=2))
    np.testing.assert_array_equal(before[1], np.random.get_state()[1])
    assert before[2:] == np.random.get_state()[2:]
    assert a.receipt()['protocol'] == 'indexed_v1'
    assert a.records[0]['key'] == [7, 0]


def test_common_event_relative_priority_survives_missing_events_and_reversed_input():
    from core.randomness import IndexedRandomness

    rng = IndexedRandomness(10)
    full = rng.ordered(list(range(12)), 'mempool_priority', (4,), identity=lambda x: (x,))
    subset = rng.ordered([8, 3, 1, 7], 'mempool_priority', (4,), identity=lambda x: (x,))
    assert subset == [i for i in full if i in {8, 3, 1, 7}]


@pytest.mark.parametrize('seed', [True, -1, 1.5])
def test_invalid_indexed_seed_is_rejected(seed):
    from core.randomness import IndexedRandomness

    with pytest.raises(ValueError):
        IndexedRandomness(seed)


@pytest.mark.parametrize('key', [(True,), (float('nan'),), ({'arbitrary': 1},), (1.5,)])
def test_keys_reject_unstable_or_nonidentity_coordinates(key):
    from core.randomness import IndexedRandomness

    with pytest.raises(ValueError):
        IndexedRandomness(1).draw('domain', key, 'normal')


def test_duplicate_order_id_is_rejected_instead_of_using_input_order_as_tiebreaker():
    from core.randomness import IndexedRandomness

    with pytest.raises(ValueError, match='Duplicate'):
        IndexedRandomness(1).ordered([2, 2], 'priority', (0,), identity=lambda x: (x,))


def test_published_trace_and_receipt_are_nonoverwriting_and_reconcile(tmp_path):
    import hashlib
    import json
    from pathlib import Path

    from core.randomness import IndexedRandomness

    rng = IndexedRandomness(1, trace=True)
    rng.draw('market', (0, 0), 'normal', size=2)
    first = rng.publish(tmp_path, {'scope': 'test'})
    second = rng.publish(tmp_path, {'scope': 'test'})
    assert first['receipt_path'] != second['receipt_path']
    raw = Path(first['trace_path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == first['trace_sha256']
    assert json.loads(raw)['key'] == [0, 0]
    assert json.loads(Path(first['receipt_path']).read_text()) == first


def test_indexed_independent_addresses_have_stable_distribution_sanity():
    from core.randomness import IndexedRandomness

    rng = IndexedRandomness(901)
    normal = np.array([rng.draw('normal_test', (i,), 'normal') for i in range(4096)])
    poisson = np.array([rng.draw('poisson_test', (i,), 'poisson', 3.) for i in range(4096)])
    assert abs(normal.mean()) < .08
    assert abs(normal.var(ddof=1)-1) < .12
    assert abs(poisson.mean()-3) < .2
    assert abs(poisson.var(ddof=1)-3) < .4
