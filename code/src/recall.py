"""Recall@k with correct handling of ties at the k-th neighbour."""

from __future__ import annotations

import numpy as np


def recall_at_k(pred_idx, truth_idx, k=10, pred_dist=None, truth_dist=None, eps=1e-5):
    """Recall@k based on neighbor IDs, including true ties at the boundary.

    ``pred_dist`` is retained for compatibility but is not compared with
    ``truth_dist`` because index and benchmark distances may use different units.
    Pass all available true neighbors and their distances to include boundary ties.
    """
    pred_idx = np.asarray(pred_idx).ravel()
    truth_idx = np.asarray(truth_idx).ravel()
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(k, len(truth_idx))
    if k == 0:
        return 0.0
    pred_k = pred_idx[:k]

    if truth_dist is not None:
        td = np.asarray(truth_dist).ravel()
        if len(td) != len(truth_idx):
            raise ValueError("truth_idx and truth_dist must have the same length")
        boundary = float(td[k - 1])
        truth_set = set(int(x) for x in truth_idx[td <= boundary + eps])
    else:
        truth_set = set(int(x) for x in truth_idx[:k])

    pred_set = set(int(x) for x in pred_k)
    return len(pred_set & truth_set) / k


def batch_recall(pred_idx, truth_idx, k=10, pred_dist=None, truth_dist=None):
    """Recall for a batch: returns mean recall@k over queries."""
    n = len(pred_idx)
    rs = []
    for i in range(n):
        pd = None if pred_dist is None else pred_dist[i]
        td = None if truth_dist is None else truth_dist[i]
        rs.append(recall_at_k(pred_idx[i], truth_idx[i], k=k, pred_dist=pd, truth_dist=td))
    return float(np.mean(rs))
