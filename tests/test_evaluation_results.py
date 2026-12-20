from copy import deepcopy

import pytest

from quito.scripts.evaluate import (
    CheckpointResultsError, ModelEvaluator, aggregate_checkpoint_results,
)


def _results():
    return {7: [
        dict(user_id=7, metrics={'mae': 1., 'mse': 2.}, n_samples=10, eval_time=2.),
        dict(user_id=7, metrics={'mse': 6., 'mae': 3.}, n_samples=10, eval_time=4.),
    ]}


def test_checkpoint_aggregation():
    results = _results()
    original = deepcopy(results)
    assert aggregate_checkpoint_results(results, 2) == [dict(
        user_id=7, metrics={'mae': 2., 'mse': 4.}, n_samples=10., eval_time=3.,
        per_ckpt_metrics=[r['metrics'] for r in results[7]],
    )]
    assert results == original


@pytest.mark.parametrize('problem', ['error', 'missing', 'zero', 'keys', 'empty', 'nan', 'inf'])
def test_checkpoint_failures(problem):
    results = _results()
    result = results[7][1]
    if problem == 'error':
        result['error'] = 'trace failed'
    elif problem == 'missing':
        results[7].pop()
    elif problem == 'zero':
        result['n_samples'] = 0
    elif problem == 'keys':
        del result['metrics']['mae']
    elif problem == 'empty':
        result['metrics'] = {}
    else:
        result['metrics']['mae'] = float(problem)
    with pytest.raises(CheckpointResultsError) as caught:
        aggregate_checkpoint_results(results, 2)
    assert any(f['user_id'] == 7 and f['ckpt_index'] == 1 and f['reason']
               for f in caught.value.failures)


def test_evaluate_user_returns_error():
    class BrokenDataset:
        def select_user_data(self, user_id):
            raise ValueError('broken trace')

    evaluator = ModelEvaluator.__new__(ModelEvaluator)
    result = evaluator.evaluate_user(7, BrokenDataset())
    assert result['error'] == 'broken trace'
    assert result['n_samples'] == 0
