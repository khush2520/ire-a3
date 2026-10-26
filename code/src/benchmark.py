"""Shared experiment schema, full-query timing, and result recording."""
import csv
import os
import tempfile
import time
from pathlib import Path
import numpy as np
from src import indexes, recall

ROOT = Path(__file__).resolve().parents[2]
FIELDNAMES = ['experiment','dataset','index','build_params','search_params',
              'recall','qps','build_time_s','index_size_bytes','bytes_per_vector',
              'tune_recall','tune_qps','timing_queries','tune_timing_queries',
              'build_threads','measurement_source']
BUILD_THREADS = int(os.environ.get('ANN_BUILD_THREADS', '4'))
HNSW_M = [8, 12, 16]
HNSW_EF = [16, 32, 64, 128]
NPROBES = [1, 2, 4, 8, 16, 32, 64]

def csv_path(quick=False):
    return Path(os.environ.get('ANN_RESULTS_CSV', ROOT/'results'/('results_quick.csv' if quick else 'results.csv')))

def append(row, quick=False):
    path=csv_path(quick);path.parent.mkdir(parents=True,exist_ok=True)
    exists=path.exists() and path.stat().st_size>0
    if exists:
        with path.open(newline='') as f:
            if next(csv.reader(f)) != FIELDNAMES:
                raise ValueError('CSV schema differs; start a new benchmark run')
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDNAMES)
        if not exists: writer.writeheader()
        writer.writerow(row)

def row(experiment,dataset,index,build,search,r,qps,build_time,size,n,
        tune_recall=None,tune_qps=None,timing_queries=5000,tune_timing_queries=5000,
        source='measured'):
    return dict(experiment=experiment,dataset=dataset,index=index,build_params=build,
                search_params=search,recall=r,qps=qps,build_time_s=build_time,
                index_size_bytes=size,bytes_per_vector=size/n,tune_recall=tune_recall,
                tune_qps=tune_qps,timing_queries=timing_queries,
                tune_timing_queries=tune_timing_queries,build_threads=BUILD_THREADS,
                measurement_source=source)

def build(factory,description):
    print('BUILD:',description,flush=True)
    start=time.perf_counter();index=factory();elapsed=time.perf_counter()-start
    size = index.index_file_size() if hasattr(index, 'index_file_size') else indexes.index_size(index)
    print(f'BUILD DONE: {description}; {elapsed:.1f}s',flush=True)
    return index,elapsed,size

def timed(search,queries):
    print(f'TIMING: {len(queries)} queries, one warm-up + three passes, one thread',flush=True)
    return indexes.measure_single_query_qps(search,queries,repeats=3,warmup=True)

def evaluate(experiment,dataset,index_name,build_params,search_params,search,
             q_tune,q_test,tune_truth,test_truth,cost,size,n,quick=False):
    tune_ids,_,_=search(q_tune)
    tune_r=recall.batch_recall(tune_ids,tune_truth[0],truth_dist=tune_truth[1])
    tune_qps=timed(search,q_tune)
    test_ids,_,_=search(q_test)
    test_r=recall.batch_recall(test_ids,test_truth[0],truth_dist=test_truth[1])
    qps=timed(search,q_test)
    result=row(experiment,dataset,index_name,build_params,search_params,test_r,qps,
               cost,size,n,tune_r,tune_qps,len(q_test),len(q_tune))
    append(result,quick)
    print(f'{experiment} {dataset} {index_name} {build_params} {search_params}: '
          f'tune={tune_r:.4f} test={test_r:.4f} qps={qps:.1f}',flush=True)
    return result

def fixed(dataset,index_name,build_params,search_params,search,queries,truth,
          cost,size,n,quick=False):
    ids,_,_=search(queries)
    r=recall.batch_recall(ids,truth[0],truth_dist=truth[1])
    qps=timed(search,queries)
    result=row('part4',dataset,index_name,build_params,search_params,r,qps,cost,size,n,
               timing_queries=len(queries),tune_timing_queries=0)
    append(result,quick)
    print(f'part4 {index_name} {build_params} {search_params}: recall={r:.4f} qps={qps:.1f}',flush=True)
    return result
