import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    'aggregate_results',
    Path(__file__).resolve().parents[1] / 'examples/data_analysis/aggregate_results.py',
)
_aggregate_results = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_aggregate_results)
pick_latest_trial = _aggregate_results.pick_latest_trial
parse_single_results = _aggregate_results.parse_single_results


def test_latest_numeric_trial():
    assert pick_latest_trial(['/run/ver_9', '/run/ver_10', '/run/ver_2']) == '/run/ver_10'
    assert pick_latest_trial([]) is None


def _parse(tmp_path, ids=(1, 2), metric=1., allow_incomplete=False):
    path = tmp_path / 'results.json'
    path.write_text(json.dumps({'final_results': [
        {'user_id': item, 'metrics': {'mae': metric}} for item in ids
    ]}))
    items = pd.DataFrame({'item_id': [1, 2], 'group_name': ['a', 'b']})
    return parse_single_results(path, items, allow_incomplete)


def test_complete_results(tmp_path):
    result = _parse(tmp_path)
    assert result['item_id'].tolist() == [1, 2]
    assert result['group_name'].tolist() == ['a', 'b']


@pytest.mark.parametrize('ids', [(1,), (1, 2, 3), ()])
def test_incomplete_results(tmp_path, ids):
    with pytest.raises(ValueError, match='item_ids'):
        _parse(tmp_path, ids)
    with pytest.warns(UserWarning, match='item_ids'):
        _parse(tmp_path, ids, allow_incomplete=True)


@pytest.mark.parametrize('metric', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_results_always_fail(tmp_path, metric):
    with pytest.raises(ValueError, match='Non-finite'):
        _parse(tmp_path, metric=metric, allow_incomplete=True)
