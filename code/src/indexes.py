"""Thin wrappers around FAISS and hnswlib indexes."""

from __future__ import annotations

import os
import time
import tempfile
import numpy as np


def _size_bytes(index):
    """Count the exact serialized byte stream without a large temporary file."""
    import faiss
    total = 0
    def consume(chunk):
        nonlocal total
        total += len(chunk)
        return len(chunk)
    writer = faiss.PyCallbackIOWriter(consume, 1024 * 1024)
    faiss.write_index(index, writer)
    return total


def build_exact_faiss(xb, build_threads=4):
    import faiss
    faiss.omp_set_num_threads(build_threads)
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


def build_hnsw(xb, M=16, efC=200, build_threads=4):
    import hnswlib
    d = xb.shape[1]
    index = hnswlib.Index(space="l2", dim=d)
    index.init_index(max_elements=len(xb), ef_construction=efC, M=M, random_seed=100)
    index.set_num_threads(build_threads)
    index.add_items(xb.astype(np.float32), np.arange(len(xb)), num_threads=build_threads)
    index.set_num_threads(1)
    return index


def search_hnsw(index, xq, k=10, efSearch=64):
    index.set_ef(efSearch)
    t0 = time.perf_counter()
    I, D = index.knn_query(xq.astype(np.float32), k=k)
    dt = time.perf_counter() - t0
    return I, D, dt


def build_ivf_flat(xb, nlist=1024, build_threads=4):
    import faiss
    d = xb.shape[1]
    faiss.omp_set_num_threads(build_threads)
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
    index.train(xb.astype(np.float32))
    index.add(xb.astype(np.float32))
    return index


def search_ivf_flat(index, xq, k=10, nprobe=1):
    import faiss
    faiss.omp_set_num_threads(1)
    index.nprobe = nprobe
    t0 = time.perf_counter()
    D, I = index.search(xq.astype(np.float32), k)
    dt = time.perf_counter() - t0
    return I, D, dt


def build_ivf_pq(xb, nlist=1024, m=8, nbits=8, build_threads=4):
    import faiss
    d = xb.shape[1]
    faiss.omp_set_num_threads(build_threads)
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits)
    index.train(xb.astype(np.float32))
    index.add(xb.astype(np.float32))
    return index


def search_ivf_pq(index, xq, k=10, nprobe=1):
    import faiss
    faiss.omp_set_num_threads(1)
    index.nprobe = nprobe
    t0 = time.perf_counter()
    D, I = index.search(xq.astype(np.float32), k)
    dt = time.perf_counter() - t0
    return I, D, dt


def measure_single_query_qps(search, queries, repeats=3, warmup=True):
    """One full warm-up pass, then median throughput of repeated full passes."""
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if len(queries) == 0:
        raise ValueError("queries must not be empty")
    gate = os.environ.get("ANN_TIMING_GATE")
    if gate and not os.path.exists(gate):
        print("Waiting for workspace cleanup before timing", flush=True)
        while not os.path.exists(gate):
            time.sleep(0.25)
    if warmup:
        for query in queries:
            search(query.reshape(1, -1))
    if warmup:
        print(f"Warm-up complete: {len(queries)} queries", flush=True)
    qps_runs = []
    for repeat in range(repeats):
        t0 = time.perf_counter()
        for query in queries:
            search(query.reshape(1, -1))
        elapsed = time.perf_counter() - t0
        qps_runs.append(len(queries) / elapsed)
        print(f"Timed pass {repeat+1}/{repeats}: {qps_runs[-1]:.1f} QPS", flush=True)
    return float(np.median(qps_runs))


def index_size(index):
    return _size_bytes(index)
