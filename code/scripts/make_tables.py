"""Generate standalone CSV result tables from a benchmark results CSV."""

import argparse
import csv
import os
import re


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS = os.path.join(ROOT, "results")
DEFAULT_CSV = os.path.join(RESULTS, "results.csv")


import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.selection import choose, cost_configuration


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows or "experiment" not in rows[0]:
        raise ValueError(f"{path} is empty or lacks experiment labels")
    for row in rows:
        for field in ("recall", "qps", "build_time_s",
                      "index_size_bytes", "bytes_per_vector"):
            row[field] = float(row[field])
    for row in rows:
        for field in ("tune_recall", "tune_qps"):
            row[field] = float(row[field]) if row.get(field) else None
        if row["experiment"] in {"part2", "part3"} and (
            row["tune_recall"] is None or (row["index"] != "exact" and row["tune_qps"] is None)
        ):
            raise ValueError("Missing tuning measurements; rerun Parts 2 and 3")
    return rows


def params(row):
    return "; ".join(
        value.replace(",", "; ")
        for value in (row["build_params"], row["search_params"])
        if value and value != "-"
    ) or "default"


def write_table(directory, filename, fields, rows):
    path = os.path.join(directory, filename)
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_tables(rows):
    part2 = [
        row for row in rows
        if row["experiment"] == "part2"
    ]
    qps_table = []
    for dataset in ("SIFT", "GloVe-100"):
        for index in ("exact", "HNSW", "IVF-Flat", "IVF-PQ"):
            candidates = [
                row for row in part2
                if row["dataset"] == dataset and row["index"] == index
            ]
            for threshold in (0.90, 0.95):
                selected = choose(candidates, threshold)
                max_recall = max(
                    (row["recall"] for row in candidates), default=None
                )
                qps_table.append({
                    "dataset": dataset,
                    "index": index,
                    "target_recall": f"{threshold:.2f}",
                    "reached": str(selected is not None and selected["recall"] >= threshold).lower(),
                    "tuning_target_reached": str(selected is not None).lower(),
                    "tune_recall": f"{selected['tune_recall']:.4f}" if selected else "",
                    "measured_recall": (
                        f"{selected['recall']:.4f}" if selected
                        else f"{max_recall:.4f}" if max_recall is not None else ""
                    ),
                    "qps": f"{selected['qps']:.1f}" if selected else "",
                    "parameters": params(selected) if selected else "",
                })

    cost_table = []
    for dataset in ("SIFT", "GloVe-100"):
        for index in ("exact", "HNSW", "IVF-Flat", "IVF-PQ"):
            candidates = [
                row for row in rows
                if row["experiment"] == "part2"
                and row["dataset"] == dataset and row["index"] == index
            ]
            selected = cost_configuration(candidates)
            if selected:
                cost_table.append({
                    "dataset": dataset,
                    "index": index,
                    "reached_recall_0.95": str(selected["recall"] >= 0.95).lower(),
                    "tuning_target_reached": str(selected["tune_recall"] >= .95).lower(),
                    "tune_recall": f"{selected['tune_recall']:.4f}",
                    "recall": f"{selected['recall']:.4f}",
                    "build_time_s": f"{selected['build_time_s']:.2f}",
                    "index_size_bytes": str(int(selected["index_size_bytes"])),
                    "bytes_per_vector": f"{selected['bytes_per_vector']:.2f}",
                    "parameters": params(selected),
                })

    scaling_table = []
    for row in rows:
        if row["experiment"] != "part3":
            continue
        match = re.search(r"(?:^|,)N=(\d+)(?:,|$)", row["build_params"])
        if not match:
            continue
        scaling_table.append({
            "N": match.group(1),
            "index": row["index"],
            "tune_recall": f"{row['tune_recall']:.4f}",
            "tune_qps": f"{row['tune_qps']:.1f}" if row["tune_qps"] is not None else "",
            "recall": f"{row['recall']:.4f}",
            "qps": f"{row['qps']:.1f}",
            "parameters": params(row),
        })
    scaling_table.sort(key=lambda row: (int(row["N"]), row["index"], row["parameters"]))

    geometry_table = []
    for row in rows:
        if row["experiment"] != "part4":
            continue
        match = re.search(r"(?:^|,)d=(\d+)(?:,|$)", row["build_params"])
        if not match:
            continue
        geometry_table.append({
            "dimension": match.group(1),
            "index": row["index"],
            "recall": f"{row['recall']:.4f}",
            "qps": f"{row['qps']:.1f}",
            "parameters": params(row),
        })
    geometry_table.sort(
        key=lambda row: (int(row["dimension"]), row["index"], row["parameters"])
    )
    return {
        "part2_recall_qps.csv": (
            ["dataset", "index", "target_recall", "reached",
             "tuning_target_reached", "tune_recall", "measured_recall", "qps", "parameters"],
            qps_table,
        ),
        "part2_index_cost.csv": (
            ["dataset", "index", "reached_recall_0.95", "tuning_target_reached", "tune_recall", "recall",
             "build_time_s", "index_size_bytes", "bytes_per_vector",
             "parameters"],
            cost_table,
        ),
        "part3_scaling.csv": (
            ["N", "index", "tune_recall", "tune_qps", "recall", "qps", "parameters"],
            scaling_table,
        ),
        "part4_hard_geometry.csv": (
            ["dimension", "index", "recall", "qps", "parameters"],
            geometry_table,
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--output-dir", default=os.path.join(RESULTS, "tables"))
    args = parser.parse_args()
    if not os.path.isfile(args.csv):
        raise FileNotFoundError(f"results CSV not found: {args.csv}")
    os.makedirs(args.output_dir, exist_ok=True)
    for filename, (fields, rows) in build_tables(load_rows(args.csv)).items():
        write_table(args.output_dir, filename, fields, rows)
        print(f"saved {os.path.join(args.output_dir, filename)}")


if __name__ == "__main__":
    main()
