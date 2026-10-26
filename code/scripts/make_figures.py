"""Generate figures from a benchmark results CSV."""

import argparse
import os, sys
import tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "ire-a3-matplotlib"))
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.selection import choose

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")
CSV = os.path.join(RESULTS, "results.csv")

def pareto_frontier(points):
    """Return the Pareto-optimal subset of (recall, qps) points.

    A point is on the frontier if no other point has both >= recall and >= qps
    (i.e. no other point dominates it).  Sorted by recall ascending.
    """
    pts = sorted({(float(r), float(q)) for r, q in points})
    frontier = []
    for recall, qps in pts:
        dominated = any(
            or_ >= recall and oq >= qps and (or_ > recall or oq > qps)
            for or_, oq in pts
        )
        if not dominated:
            frontier.append((recall, qps))
    return frontier


def parse_n(row):
    return int(str(row["build_params"]).split("N=")[1].split(",")[0])



def scaling_points(rows, index):
    """One tuning-selected held-out point per N, across all build settings."""
    groups = {}
    for row in rows:
        if row['experiment'] == 'part3' and row['index'] == index:
            groups.setdefault(parse_n(row), []).append(row)
    points = []
    for n, candidates in sorted(groups.items()):
        selected = choose(candidates, .95)
        if selected is not None:
            points.append((n, selected['qps']))
    return points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=CSV)
    parser.add_argument("--output-dir", default=os.path.join(RESULTS, "figures"))
    args = parser.parse_args()
    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"results CSV not found: {args.csv}")
    os.makedirs(args.output_dir, exist_ok=True)
    from scripts.make_tables import load_rows
    df = pd.DataFrame(load_rows(args.csv))
    if "experiment" not in df.columns:
        raise ValueError(
            "results.csv is missing the experiment column; rerun the benchmarks "
            "with the current scripts before generating figures"
        )
    # Per-dataset recall vs QPS (Part 2 only: single dataset, no N= subsets)
    for ds in ["SIFT", "GloVe-100"]:
        sub = df[(df["dataset"] == ds) & (df["experiment"] == "part2")]
        if sub.empty: continue
        fig, ax = plt.subplots(figsize=(7,5))
        for idx in ["HNSW","IVF-Flat","IVF-PQ"]:
            d = sub[sub["index"]==idx]
            if d.empty: continue
            front = pareto_frontier(list(zip(d["recall"], d["qps"])))
            if not front: continue
            fr, fq = zip(*front)
            ax.plot(fr, fq, marker="o", label=idx)
        # exact baseline (all exact rows for this dataset)
        ex = sub[sub["index"]=="exact"]
        if not ex.empty:
            ax.scatter(ex["recall"], ex["qps"], marker="*", s=200, label="Exact", zorder=5)
        ax.set_xlabel("Recall@10"); ax.set_ylabel("QPS (single thread)")
        ax.set_title(f"Recall@10 vs QPS - {ds}")
        ax.grid(True, alpha=0.3); ax.legend()
        fig.tight_layout()
        fig.savefig(
            os.path.join(args.output_dir, f"recall_qps_{ds.replace('-','')}.png"),
            dpi=150,
        )
        plt.close(fig)
        print("saved", ds)
    # Scaling figure (Part 3: subset rows N=... only)
    sc = df[(df["dataset"] == "SIFT") & (df["experiment"] == "part3")]
    if not sc.empty:
        fig, ax = plt.subplots(figsize=(7,5))
        for idx in ["exact","HNSW","IVF-Flat"]:
            points = scaling_points(sc.to_dict("records"), idx)
            if not points: continue
            Ns, qs = zip(*points)
            ax.plot(Ns, qs, marker="o", label=idx)
        ax.set_xlabel("N (vectors)"); ax.set_ylabel("Test QPS (tuning recall target 0.95)")
        ax.set_title("Scaling on SIFT"); ax.grid(True, alpha=0.3); ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.output_dir, "scaling_sift.png"), dpi=150)
        plt.close(fig)
        print("saved scaling")
    # Part4 dimension figure
    p4 = df[(df["dataset"] == "synthetic") & (df["experiment"] == "part4")]
    if not p4.empty:
        fig, ax = plt.subplots(figsize=(7,5))
        for idx in ["HNSW","IVF-Flat"]:
            d = p4[p4["index"] == idx]
            if idx == "HNSW":
                d = d[d["search_params"] == "efSearch=64"]
            else:
                d = d[d["search_params"] == "nprobe=16"]
            if d.empty: continue
            # parse d from build_params
            ds=[]; rs=[]
            for _, row in d.iterrows():
                dd = int(str(row["build_params"]).split("d=")[1].split(",")[0])
                ds.append(dd); rs.append(row["recall"])
            # average per d
            tmp = pd.DataFrame({"d":ds,"r":rs})
            agg = tmp.groupby("d")["r"].max()
            ax.plot(agg.index, agg.values, marker="o", label=idx)
        ax.set_xlabel("Dimension d"); ax.set_ylabel("Recall@10 (fixed search budget)")
        ax.set_title("Hard geometry: dimension"); ax.grid(True, alpha=0.3); ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.output_dir, "hardgeom_dim.png"), dpi=150)
        plt.close(fig)
        print("saved hardgeom")
    print("figures done")

if __name__=="__main__":
    main()
