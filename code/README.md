# Assignment 3: Benchmarking Approximate Nearest Neighbour Search

CS4.406 Information Retrieval & Extraction

Repository: https://github.com/khush2520/ire-a3

Run commands from `code/`.

## Setup

```bash
python3 -m venv ../.venv
source ../.venv/bin/activate
pip install -r requirements.txt
```

Data are downloaded into `../data/` if missing.

## One-command reproduction

```bash
bash run_all.sh
```

This runs tests and all experiments, then generates and publishes measurements,
figures and tables:

- `../results/results.csv`
- `../results/figures/` and `../results/tables/`

The full benchmark can take substantial time. The console names the staging
folder so measurements remain recoverable if later artifact generation fails.
Resume an interrupted staging directory with
`python scripts/run_all.py --resume-stage /path/to/stage`. Completed exact
baselines are retained; other incomplete phases are remeasured. Index size is
counted without writing large temporary index files, reducing disk use.

Regenerate artifacts from a completed measured CSV without rebuilding indexes:

```bash
python scripts/run_all.py --render-only /path/to/results.csv
```

Quick mode keeps the same parameter grids but uses smaller data/query sets:

```bash
bash run_all.sh --quick
```

It writes `../results/results_quick.csv`, `../results/figures_quick/`,
`../results/tables_quick/` and `report_quick/`. Full outputs stay unchanged.
Quick runs validate the pipeline and are not submission measurements.
Select an interpreter with `PYTHON=/path/to/python bash run_all.sh`.

## Measurement protocol

SIFT has 1M 128-dimensional vectors; GloVe has 1,183,514 100-dimensional vectors.
GloVe is normalized; every index uses L2 rankings. Queries 0–4999 are reserved for
tuning, and all queries 5000–9999 are used for reporting and timing.

Every sequential timing uses one complete warm-up pass followed by three complete
passes, reporting median `query_count / elapsed_time`. Queries use one thread.
Index construction allows up to four threads, recorded separately in the CSV.
Parallel graph construction may vary between runs despite its fixed seed.
The full-dataset exact baseline is measured once in Part 1 and reused in Parts
2–3. It has no settings to tune, so its tuning speed field is intentionally blank.
All approximate configurations have separately measured tuning recall and speed.

Part 2 grids:

- HNSW: `M={8,12,16}`, `efConstruction=200`, `efSearch={16,32,64,128}`. Full GloVe also tests `M=24`, `efSearch={64,128,256,512}` in ascending order, stopping when tuning recall exceeds 0.95.
- IVF-Flat: `nlist={1024,4096}`, `nprobe={1,2,4,8,16,32,64}`.
- IVF-PQ: `nlist=1024`, 8-bit codes; SIFT `m={32,64}`, GloVe `m={25,50}`;
  all `nprobe={1,2,4,8,16,32,64}`.

Every requested configuration is measured; there is no early stopping.
Select the fastest tuning configuration meeting each recall threshold, then
report its held-out speed and achieved recall, including any test shortfall.
Serialized index bytes measure storage, not peak process RAM.

Part 3 uses the first 100K, 300K and 1M SIFT vectors, recomputing exact truth for
smaller subsets and testing all HNSW grid combinations at each size. The 1M point
reuses identical Part 2 settings, explicitly marked as references in the CSV.
Part 4 uses seed-42 uniform vectors at dimensions 32,64,128,256, N=50K and 5,000
held-out queries per dimension. Its fixed M=16 and search budgets isolate the
geometry change; it is deliberately not another M-tuning experiment.

Quick mode uses 100K vectors for Part 2, 10K/30K/100K for Part 3, and 5K for
Part 4, with 128 queries per split. IVF nlist is reduced accordingly.

## Layout and Git

`src/` contains shared data, recall, timing, schema and index helpers; `scripts/`
contains the experiments and generation tools; `tests/` contains regressions.
`hypothesis.md` preserves the experiment hypotheses.

The repository tracks the project layout directly; `.git` is stored under
`code/`, and the containing project directory is its working tree. Run Git
commands from `code/`. Result files exist once in their canonical paths.

Run unit tests with `python -m pytest tests -q`.
