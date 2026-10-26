# Hypotheses

## Part 3: Scaling on SIFT
Hypothesis: As N grows from 100K to 300K to 1M, exact search QPS drops roughly
inversely with N (cost ~linear in N). HNSW keeps QPS at recall 0.95 roughly stable
or slowly declining because search is O(log N), but build time and memory grow.
IVF-Flat QPS declines moderately because nprobe fixed but list sizes grow. Exact
search degrades the most steeply.

## Part 4: Hard geometry (dimension)
Hypothesis: With uniformly random vectors in increasing dimension d, nearest
neighbours become barely closer than the rest (concentration of measure), so recall
at a fixed search budget drops for every index as d grows, and HNSW degrades
most because graph navigation relies on relative distance gaps.
