"""Full requested HNSW/PQ grids, tuning-only selection, full held-out timing."""
import argparse,os,sys,csv
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from src import data,indexes,benchmark as bench


def run_dataset(name,filename,normalize,quick=False,only=None):
    xb,queries,truth,dist=data.load_hdf5(bench.ROOT/'data'/filename)
    if normalize: xb=data.normalize(xb);queries=data.normalize(queries)
    xb=np.ascontiguousarray(xb,dtype=np.float32)
    if quick: xb=xb[:100_000]
    count=128 if quick else 5000
    qt=np.ascontiguousarray(queries[:count],dtype=np.float32)
    qv=np.ascontiguousarray(queries[5000:5000+count],dtype=np.float32)
    path=bench.csv_path(quick)
    saved=[]
    if path.exists():
        with path.open(newline='') as f: saved=list(csv.DictReader(f))
    baseline=next((r for r in saved if r['experiment']=='part1' and r['dataset']==name
                   and 'timing=single' in r['search_params'] and int(r['timing_queries'])==count),None)
    if baseline is None:
        raise ValueError('Run Part 1 in the same CSV first; exact throughput is measured once and reused')
    if quick:
        exact,_,_=bench.build(lambda:indexes.build_exact_faiss(xb,bench.BUILD_THREADS),f'{name} quick truth')
        ti,td,_=indexes.search_exact(exact,qt,k=100);vi,vd,_=indexes.search_exact(exact,qv,k=100)
        tune_truth,test_truth=(ti,td),(vi,vd)
        del exact
    else: tune_truth,test_truth=(truth[:count],dist[:count]),(truth[5000:5000+count],dist[5000:5000+count])
    prefix=f'N={len(xb)},' if quick else ''
    base=dict(baseline);base.update(experiment='part2',search_params='-',measurement_source='part1')
    if only is None: bench.append(base,quick)
    def evaluate(index_name,bp,sp,search,cost,size):
        return bench.evaluate('part2',name,index_name,prefix+bp,sp,search,qt,qv,
                              tune_truth,test_truth,cost,size,len(xb),quick)
    for M in (bench.HNSW_M if only is None or 'HNSW' in only else []):
        index,cost,size=bench.build(lambda:indexes.build_hnsw(xb,M=M,efC=200,build_threads=bench.BUILD_THREADS),f'{name} HNSW M={M}')
        for ef in bench.HNSW_EF:
            evaluate('HNSW',f'M={M},efC=200',f'efSearch={ef}',
                     lambda q:indexes.search_hnsw(index,q,efSearch=ef),cost,size)
        del index
    if name=='GloVe-100' and not quick and only is None:
        index,cost,size=bench.build(lambda:indexes.build_hnsw(xb,M=24,efC=200,build_threads=bench.BUILD_THREADS),f'{name} HNSW M=24')
        for ef in (64,128,256,512):
            result=evaluate('HNSW','M=24,efC=200',f'efSearch={ef}',
                            lambda q:indexes.search_hnsw(index,q,efSearch=ef),cost,size)
            if result['tune_recall']>0.95: break
        del index
    for nlist in (([128,256] if quick else [1024,4096]) if only is None or 'IVF-Flat' in only else []):
        index,cost,size=bench.build(lambda:indexes.build_ivf_flat(xb,nlist,bench.BUILD_THREADS),f'{name} IVF-Flat nlist={nlist}')
        for npb in bench.NPROBES:
            evaluate('IVF-Flat',f'nlist={nlist}',f'nprobe={npb}',
                     lambda q:indexes.search_ivf_flat(index,q,nprobe=npb),cost,size)
        del index
    nlist=128 if quick else 1024
    for m in (([25,50] if name=='GloVe-100' else [32,64]) if only is None or 'IVF-PQ' in only else []):
        index,cost,size=bench.build(lambda:indexes.build_ivf_pq(xb,nlist,m,8,bench.BUILD_THREADS),f'{name} IVF-PQ m={m}')
        for npb in bench.NPROBES:
            evaluate('IVF-PQ',f'nlist={nlist},m={m}',f'nprobe={npb}',
                     lambda q:indexes.search_ivf_pq(index,q,nprobe=npb),cost,size)
        del index

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');args=parser.parse_args()
    run_dataset('SIFT','sift-128-euclidean.hdf5',False,args.quick)
    run_dataset('GloVe-100','glove-100-angular.hdf5',True,args.quick)
