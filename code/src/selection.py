"""Choose configurations using tuning measurements only.

Reported recall/QPS always come from the held-out split. Never substitute test
measurements when tuning metadata is missing.
"""


def choose(rows, threshold=None):
    if threshold is None:
        return max(rows, key=lambda row: (row.get('tune_qps') or 0.0)) if rows else None
    eligible = [row for row in rows if row['tune_recall'] >= threshold]
    return max(eligible, key=lambda row: (row.get('tune_qps') or 0.0)) if eligible else None


def cost_configuration(rows, threshold=0.95):
    selected = choose(rows, threshold)
    return selected or max(rows, key=lambda row: (row['tune_recall'], (row.get('tune_qps') or 0.0)), default=None)
