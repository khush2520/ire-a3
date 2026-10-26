from scripts.make_tables import build_tables
from src.selection import choose


def test_selection_uses_only_tuning_split():
    rows = [
        dict(tune_recall=0.91, tune_qps=100, recall=0.99, qps=500),
        dict(tune_recall=0.96, tune_qps=80, recall=0.94, qps=20),
        dict(tune_recall=0.97, tune_qps=60, recall=0.98, qps=1000),
    ]
    assert choose(rows, .95) is rows[1]
    assert choose(rows, .99) is None
    assert choose(rows, .90) is rows[0]


def test_exact_rows_are_included_and_test_threshold_failure_is_explicit():
    base = dict(experiment='part2', dataset='SIFT', build_params='-',
                search_params='-', build_time_s=1, index_size_bytes=100,
                bytes_per_vector=10)
    rows = [dict(base, index='exact', recall=1, qps=10, tune_recall=1, tune_qps=9),
            dict(base, index='HNSW', recall=.94, qps=100, tune_recall=.96, tune_qps=90)]
    table = build_tables(rows)['part2_recall_qps.csv'][1]
    exact = next(r for r in table if r['dataset']=='SIFT' and r['index']=='exact' and r['target_recall']=='0.95')
    assert exact['reached'] == 'true'
    hnsw = next(r for r in table if r['dataset']=='SIFT' and r['index']=='HNSW' and r['target_recall']=='0.95')
    assert hnsw['tuning_target_reached'] == 'true'
    assert hnsw['reached'] == 'false'
    assert hnsw['measured_recall'] == '0.9400'


def test_exact_baseline_does_not_need_a_tuning_speed_measurement():
    baseline = dict(index='exact', tune_recall=1., tune_qps=None, qps=50.)
    assert choose([baseline], .95) is baseline
