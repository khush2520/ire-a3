import csv

from scripts import part3_scaling


def write_reference(path, omit_ivf=False):
    rows = []
    for index, build, settings in [
        ('exact', '-', [('-', 1.0)]),
        *[(
            'HNSW', f'M={m},efC=200', [('efSearch=16', .8), ('efSearch=32', .92), ('efSearch=64', .96), ('efSearch=128', .98)]
          ) for m in (8,12,16)],
        ('IVF-Flat', 'nlist=1024', [(f'nprobe={p}', r) for p, r in [(1,.5),(2,.6),(4,.7),(8,.8),(16,.96),(32,.98),(64,.99)]]),
    ]:
        if omit_ivf and index == 'IVF-Flat':
            continue
        for setting, tune_recall in settings:
            rows.append(dict(experiment='part2', dataset='SIFT', index=index,
                             build_params=build, search_params=setting,
                             recall=.99 if index != 'exact' else 1., qps=100,
                             build_time_s=12, index_size_bytes=100_000_000,
                             bytes_per_vector=100, tune_recall=tune_recall, tune_qps=90))
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=part3_scaling.FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_scaling_reference_preserves_measured_values_and_provenance(tmp_path, monkeypatch):
    path = tmp_path/'results.csv'
    source = write_reference(path)
    monkeypatch.setattr(part3_scaling, 'CSV', str(path))
    assert part3_scaling.reuse_full_reference(1_000_000)
    rows = list(csv.DictReader(path.open()))
    reused = [r for r in rows if r['experiment'] == 'part3']
    assert len(reused) == len(source)
    assert all('reference=part2' in r['build_params'] for r in reused)
    assert {r['search_params'] for r in reused if r['index'] == 'HNSW'} == {'efSearch=16','efSearch=32','efSearch=64','efSearch=128'}
    # High test recall at ef=16 must not cause an early tuning stop.
    assert all(float(r['qps']) == 100 and float(r['tune_qps']) == 90 for r in reused)


def test_incomplete_reference_falls_back_without_appending_partial_rows(tmp_path, monkeypatch):
    path = tmp_path/'results.csv'
    write_reference(path, omit_ivf=True)
    before = path.read_bytes()
    monkeypatch.setattr(part3_scaling, 'CSV', str(path))
    assert not part3_scaling.reuse_full_reference(1_000_000)
    assert path.read_bytes() == before
    assert not part3_scaling.reuse_full_reference(300_000)
