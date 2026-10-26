import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.recall import recall_at_k


def test_perfect():
    truth = np.arange(10); pred = np.arange(10)
    assert recall_at_k(pred, truth, k=10) == 1.0

def test_none():
    truth = np.arange(10); pred = np.arange(10, 20)
    assert recall_at_k(pred, truth, k=10) == 0.0

def test_tie_at_boundary_not_mistake():
    truth = np.arange(11)
    d_truth = np.array([0.1]*9 + [0.5, 0.5])
    pred = np.array([0,1,2,3,4,5,6,7,8,10])
    r = recall_at_k(pred, truth, k=10, truth_dist=d_truth)
    assert r == 1.0, r

def test_partial():
    truth = np.arange(10); pred = np.array([0,1,2,3,4,10,11,12,13,14])
    assert abs(recall_at_k(pred, truth) - 0.5) < 1e-9

def test_nonmatching_id_is_not_accepted_by_distance():
    truth = np.arange(10)
    pred = np.array([0,1,2,3,4,5,6,7,8,99])
    truth_dist = np.arange(10, dtype=float)
    # Prediction distances can be squared-L2 while ground truth distances are
    # Euclidean; only IDs from the tie-expanded truth set count as hits.
    pred_dist = np.zeros(10)  # Deliberately in an incompatible distance scale.
    assert recall_at_k(pred, truth, k=10, pred_dist=pred_dist, truth_dist=truth_dist) == 0.9

def test_duplicate_predictions_count_once():
    truth = np.arange(10)
    pred = np.array([0,0,1,2,3,4,5,6,7,8])
    assert recall_at_k(pred, truth, k=10) == 0.9
