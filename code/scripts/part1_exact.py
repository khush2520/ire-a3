"""Exact references: one timing protocol and one baseline per full dataset."""
import argparse,os,sys,time,csv
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from src import data,indexes,recall,benchmark as bench


def run(name,filename,normalize=False,quick=False,resume=False):
    if resume and bench.csv_path(quick).exists():
        with bench.csv_path(quick).open(newline="") as f: existing=list(csv.DictReader(f))
        modes={r["search_params"].split(",")[0] for r in existing if r["experiment"]=="part1" and r["dataset"]==name}
        if modes=={"timing=single","timing=batch"}:
            print("Reusing completed Part 1 baseline:",name,flush=True)
            return
        if modes:
            with bench.csv_path(quick).open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=bench.FIELDNAMES);writer.writeheader()
                writer.writerows(r for r in existing if not (r["experiment"]=="part1" and r["dataset"]==name))
    xb,queries,truth,dist=data.load_hdf5(bench.ROOT/'data'/filename)
    if normalize: xb=data.normalize(xb);queries=data.normalize(queries)
    xb=np.ascontiguousarray(xb,dtype=np.float32)
    if quick: xb=xb[:100_000]
    count=128 if quick else 5000
    q_tune=np.ascontiguousarray(queries[:count],dtype=np.float32)
    q_test=np.ascontiguousarray(queries[5000:5000+count],dtype=np.float32)
    exact,cost,size=bench.build(lambda:indexes.build_exact_faiss(xb,bench.BUILD_THREADS),f'{name} exact')
    tune_ids,tune_dist,_=indexes.search_exact(exact,q_tune,k=100 if quick else 10)
    test_ids,test_dist,_=indexes.search_exact(exact,q_test,k=100 if quick else 10)
    tune_truth=(tune_ids,tune_dist) if quick else (truth[:count],dist[:count])
    test_truth=(test_ids,test_dist) if quick else (truth[5000:5000+count],dist[5000:5000+count])
    tr=recall.batch_recall(tune_ids,tune_truth[0],truth_dist=tune_truth[1])
    r=recall.batch_recall(test_ids,test_truth[0],truth_dist=test_truth[1])
    if tr!=1.0 or r!=1.0: raise AssertionError(f'{name}: exact truth mismatch {tr}, {r}')
    search=lambda q:indexes.search_exact(exact,q,k=10,threads=1)
    qps=bench.timed(search,q_test)
    build=f'N={len(xb)}' if quick else '-'
    # Exact has one fixed setting: no tuning speed is needed or used for selection.
    bench.append(bench.row('part1',name,'exact',build,f'timing=single,queries={count},threads=1',
                          r,qps,cost,size,len(xb),tr,None,count,0),quick)
    search(q_test) # full batch warm-up
    times=[search(q_test)[2] for _ in range(3)]
    batch_qps=count/float(np.median(times))
    bench.append(bench.row('part1',name,'exact',build,f'timing=batch,queries={count},threads=1',
                          r,batch_qps,cost,size,len(xb),timing_queries=count,tune_timing_queries=0),quick)
    print(f'{name}: single={qps:.1f} QPS; batch={batch_qps:.1f} QPS; recall={r:.4f}',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    run('SIFT','sift-128-euclidean.hdf5',False,args.quick,args.resume)
    run('GloVe-100','glove-100-angular.hdf5',True,args.quick,args.resume)
