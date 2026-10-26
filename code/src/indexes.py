"""Thin wrappers around FAISS and hnswlib indexes."""

from __future__ import annotations

import os
import time
import tempfile
import numpy as np


def _size_bytes(index):
    fd, path = tempfile.mkstemp()
    os.close(fd)
    import faiss
    faiss.write_index(index, path)
    sz = os.path.getsize(path)
    os.remove(path)
    return sz


def build_exact_faiss(xb):
    import faiss
    d = xb.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(xb.astype(np.float32))
    return index


def search_exact(index, xq, k=10, threads=1):
    import faiss
    if threads is not None:
        faiss.omp_set_num_threads(threads)
    t0 = time.perf_counter()
    D, I = index.search(xq.astype(np.float32), k)
    dt = time.perf_counter() - t0
    return I, D, dt


def search_exact_single(index, xq, k=10, repeats=3, threads=1):
    import faiss
    if threads is not None:
        faiss.omp_set_num_threads(threads)
    times = []
    Is = []; Ds = []
    for repeat in range(repeats):
        repeat_times = []
        for q in xq:
            t0 = time.perf_counter()
            D, I = index.search(q.reshape(1, -1).astype(np.float32), k)
            repeat_times.append(time.perf_counter() - t0)
            if repeat == 0:
                Is.append(I[0]); Ds.append(D[0])
        times.extend(repeat_times)
    return np.array(Is), np.array(Ds), float(np.median(times))


def measure_single_query_qps(search, queries, repeats=3):
    """Measure single-query throughput as median QPS across repeated passes."""
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if len(queries) == 0:
        raise ValueError("queries must not be empty")
    qps_runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for query in queries:
            search(query.reshape(1, -1))
        elapsed = time.perf_counter() - t0
        qps_runs.append(len(queries) / elapsed)
    return float(np.median(qps_runs))


def index_size(index):
    return _size_bytes(index)
