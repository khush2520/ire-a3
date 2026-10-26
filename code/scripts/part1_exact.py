"""Part 1: exact baseline, recall verification, single vs batch timing."""

import argparse, os, sys, time
import csv
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data, indexes, recall

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")
os.makedirs(RESULTS, exist_ok=True)
CSV = os.path.join(RESULTS, "results.csv")
CSV = os.environ.get("ANN_RESULTS_CSV", CSV)
FIELDNAMES = [
    "experiment", "dataset", "index", "build_params", "search_params",
    "recall", "qps", "build_time_s", "index_size_bytes", "bytes_per_vector", "tune_recall", "tune_qps",
]


def append_result(row):
    exists = os.path.exists(CSV)
    with open(CSV, "a", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def run(dataset_name, fname, normalize=False, quick=False):
    print("===", dataset_name)
    train, test, neighbors, distances = data.load_hdf5(os.path.join(DATA, fname))
    if normalize:
        train = data.normalize(train); test = data.normalize(test)
    train = np.ascontiguousarray(train, dtype=np.float32)
    test = np.ascontiguousarray(test, dtype=np.float32)
    if quick:
        train = train[:100_000]
        q_test = test[5000:5128]
        nn_test = d_test = None
    else:
        q_tune, q_test, _, nn_test, _, d_test = data.split_queries(
            test, neighbors, distances, 5000
        )

    import faiss
    faiss.omp_set_num_threads(1)
    default_threads = 1
    t0 = time.perf_counter()
    index = indexes.build_exact_faiss(train)
    build_time = time.perf_counter() - t0
    if quick:
        nn_test, d_test, _ = indexes.search_exact(index, q_test, k=100)

    sample_count = min(200, len(q_test))
    I, _, _ = indexes.search_exact(index, q_test[:sample_count], k=10)
    r = recall.batch_recall(
        I, nn_test[:sample_count], k=10, truth_dist=d_test[:sample_count]
    )
    print("exact recall (200q):", r)
    verify_count = min(500, len(q_test))
    I, _, _ = indexes.search_exact(index, q_test[:verify_count], k=10)
    r = recall.batch_recall(
        I, nn_test[:verify_count], k=10, truth_dist=d_test[:verify_count]
    )
    print("exact recall (500q):", r)
    if not np.isclose(r, 1.0):
        raise AssertionError(f"Exact search disagrees with stored truth: {r}")

    q = q_test
    Is, Ds, t_single = indexes.search_exact_single(index, q, k=10, threads=default_threads)
    batch_runs = [indexes.search_exact(index, q_test, k=10, threads=1) for _ in range(3)]
    Isb, Dsb, _ = batch_runs[-1]
    t_batch = float(np.median([run[2] for run in batch_runs]))
    print(f"single median per-query: {t_single*1000:.3f} ms -> {1/t_single:.1f} QPS")
    r = recall.batch_recall(Isb, nn_test, k=10, truth_dist=d_test)
    if not np.isclose(r, 1.0):
        raise AssertionError(f"Full held-out exact recall is {r}")
    print(f"batch total: {t_batch*1000:.1f} ms -> {len(q_test)/t_batch:.1f} QPS")
    print(f"speedup batch/single: {t_single/(t_batch/len(q_test)):.1f}x")
    size = indexes.index_size(index)
    for mode, qps, query_count in [
        ("single", 1 / t_single, len(q)),
        ("batch", len(q_test) / t_batch, len(q_test)),
    ]:
        append_result({
            "experiment": "part1",
            "dataset": dataset_name,
            "index": "exact",
            "build_params": f"N={len(train)}" if quick else "-",
            "search_params": f"timing={mode},queries={query_count},threads=1",
            "recall": round(r, 4),
            "qps": round(qps, 1),
            "build_time_s": round(build_time, 2),
            "index_size_bytes": size,
            "bytes_per_vector": round(size / len(train), 2),
        })
    return index, train, q_test, nn_test, d_test

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run("SIFT", "sift-128-euclidean.hdf5", normalize=False, quick=args.quick)
    run("GloVe-100", "glove-100-angular.hdf5", normalize=True, quick=args.quick)
