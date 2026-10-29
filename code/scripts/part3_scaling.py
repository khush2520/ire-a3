"""Scaling with the same grids and timing protocol as the full benchmark."""
import argparse,csv,os,sys
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from src import data,indexes,recall,benchmark as bench
from scripts.make_tables import load_rows
FIELDNAMES=bench.FIELDNAMES
CSV=str(bench.csv_path())


def reuse_full_reference(vector_count):
    if vector_count!=1_000_000 or not os.path.exists(CSV): return False
    rows=load_rows(CSV);groups=[]
    requested=[('exact','-',['-'])]
    requested += [('HNSW',f'M={m},efC=200',[f'efSearch={e}' for e in bench.HNSW_EF]) for m in bench.HNSW_M]
    requested += [('IVF-Flat','nlist=1024',[f'nprobe={p}' for p in bench.NPROBES])]
    for name,build,settings in requested:
        candidates={r['search_params']:r for r in rows if r['experiment']=='part2'
                    and r['dataset']=='SIFT' and r['index']==name and r['build_params']==build}
        if any(s not in candidates for s in settings): return False
        for setting in settings:
            r=dict(candidates[setting]);r['index_size_bytes']=int(r['index_size_bytes']);suffix='' if build=='-' else ','+build
            r.update(experiment='part3',build_params=f'N={vector_count}{suffix},reference=part2',measurement_source='part2')
            groups.append(r)
    with open(CSV,'a',newline='') as f: csv.DictWriter(f,fieldnames=FIELDNAMES).writerows(groups)
    print('N=1M: reusing all identical Part 2 reference settings',flush=True)
    return True


def main(quick=False):
    xb_all,q,_,_=data.load_hdf5(bench.ROOT/'data/sift-128-euclidean.hdf5')
    count=128 if quick else 5000
    qt=np.ascontiguousarray(q[:count],dtype=np.float32)
    qv=np.ascontiguousarray(q[5000:5000+count],dtype=np.float32)
    for n in ([10_000,30_000,100_000] if quick else [100_000,300_000,1_000_000]):
        if not quick and reuse_full_reference(n): continue
        xb=np.ascontiguousarray(xb_all[:n],dtype=np.float32)
        exact,cost,size=bench.build(lambda:indexes.build_exact_faiss(xb,bench.BUILD_THREADS),f'SIFT exact N={n}')
        ti,td,_=indexes.search_exact(exact,qt,k=100);vi,vd,_=indexes.search_exact(exact,qv,k=100)
        ids,_,_=indexes.search_exact(exact,qv,k=10)
        r=recall.batch_recall(ids,vi,truth_dist=vd)
        if r!=1.0: raise AssertionError('Subset exact truth mismatch')
        qps=bench.timed(lambda q:indexes.search_exact(exact,q,k=10),qv)
        bench.append(bench.row('part3','SIFT','exact',f'N={n}','-',r,qps,cost,size,n,1.0,None,count,0),quick)
        del exact
        def evaluate(name,bp,sp,search,cost,size):
            return bench.evaluate('part3','SIFT',name,f'N={n},'+bp,sp,search,
                                  qt,qv,(ti,td),(vi,vd),cost,size,n,quick)
        for m in bench.HNSW_M:
            index,cost,size=bench.build(lambda:indexes.build_hnsw(xb,m,200,bench.BUILD_THREADS),f'SIFT N={n} HNSW M={m}')
            for ef in bench.HNSW_EF:
                evaluate('HNSW',f'M={m},efC=200',f'efSearch={ef}',
                         lambda q:indexes.search_hnsw(index,q,efSearch=ef),cost,size)
            del index
        nlist=64 if quick else 1024
        index,cost,size=bench.build(lambda:indexes.build_ivf_flat(xb,nlist,bench.BUILD_THREADS),f'SIFT N={n} IVF-Flat')
        for npb in bench.NPROBES:
            evaluate('IVF-Flat',f'nlist={nlist}',f'nprobe={npb}',
                     lambda q:indexes.search_ivf_flat(index,q,nprobe=npb),cost,size)
        del index

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');args=parser.parse_args()
    main(args.quick)
