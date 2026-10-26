"""Data loading for ann-benchmarks HDF5 files."""

from __future__ import annotations

import os
import numpy as np


def load_hdf5(path):
    import h5py
    with h5py.File(path, "r") as f:
        train = np.array(f["train"])
        test = np.array(f["test"])
        neighbors = np.array(f["neighbors"])
        distances = np.array(f["distances"]) if "distances" in f else None
    return train, test, neighbors, distances


def normalize(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.where(n == 0, 1.0, n)
    return (x / n).astype(np.float32)


def split_queries(test, neighbors, distances=None, n_tune=5000):
    """Split queries in half: first n_tune for tuning, rest for reporting."""
    q_tune = test[:n_tune]
    q_test = test[n_tune:]
    nn_tune = neighbors[:n_tune]
    nn_test = neighbors[n_tune:]
    if distances is not None:
        d_tune = distances[:n_tune]
        d_test = distances[n_tune:]
        return q_tune, q_test, nn_tune, nn_test, d_tune, d_test
    return q_tune, q_test, nn_tune, nn_test, None, None
