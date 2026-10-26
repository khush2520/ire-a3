import numpy as np

from src.indexes import measure_single_query_qps


def test_single_query_qps_runs_each_query_once_per_repeat():
    queries = np.zeros((4, 2), dtype=np.float32)
    calls = []

    qps = measure_single_query_qps(
        lambda query: calls.append(query.shape),
        queries,
        repeats=3,
        warmup=False,
    )

    assert calls == [(1, 2)] * 12
    assert qps > 0


def test_full_warmup_pass_is_outside_timed_repeats():
    queries = np.zeros((4, 2), dtype=np.float32)
    calls = []
    measure_single_query_qps(lambda q: calls.append(q.shape), queries, repeats=3)
    assert len(calls) == 4 * (1 + 3)


def test_warmup_is_excluded_and_median_pass_throughput_is_reported(monkeypatch):
    from src import indexes
    queries = np.zeros((4, 2), dtype=np.float32)
    calls = []
    timestamps = iter([0., 1., 1., 3., 3., 7.])
    def clock():
        assert len(calls) >= 4  # A complete warm-up must precede the timer.
        return next(timestamps)
    monkeypatch.setattr(indexes.time, 'perf_counter', clock)
    assert measure_single_query_qps(lambda q: calls.append(q), queries, repeats=3) == 2.
