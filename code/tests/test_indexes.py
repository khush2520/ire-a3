import numpy as np

from src.indexes import measure_single_query_qps


def test_single_query_qps_runs_each_query_once_per_repeat():
    queries = np.zeros((4, 2), dtype=np.float32)
    calls = []

    qps = measure_single_query_qps(
        lambda query: calls.append(query.shape),
        queries,
        repeats=3,
    )

    assert calls == [(1, 2)] * 12
    assert qps > 0
