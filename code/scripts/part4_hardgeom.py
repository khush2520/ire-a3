"""Seeded controlled geometry experiment, with full held-out query timing."""
import argparse,os,sys
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from src import indexes,benchmark as bench


def main(quick=False):
    rng=np.random.default_rng(42)
    n=5000 if quick else 50_000
    qcount=256 if quick else 10_000
    nlist=32 if quick else 256
    for dim in [32,64,128,256]:
        xb=rng.uniform(-1,1,(n,dim)).astype(np.float32)
        q=rng.uniform(-1,1,(qcount,dim)).astype(np.float32)[qcount//2:]
        exact,cost,size=bench.build(lambda:indexes.build_exact_faiss(xb,bench.BUILD_THREADS),f'synthetic d={dim} exact')
        ti,td,_=indexes.search_exact(exact,q,k=100)
        def fixed(name,bp,sp,search,cost,size):
            return bench.fixed('synthetic',name,f'd={dim},N={n}'+bp,sp,search,q,(ti,td),cost,size,n,quick)
        result=fixed('exact','','-',lambda q:indexes.search_exact(exact,q),cost,size)
        if result['recall']!=1.0: raise AssertionError('Synthetic exact recall mismatch')
        del exact
        index,cost,size=bench.build(lambda:indexes.build_hnsw(xb,16,200,bench.BUILD_THREADS),f'synthetic d={dim} HNSW')
        for ef in [32,64]:
            fixed('HNSW',',M=16',f'efSearch={ef}',lambda q:indexes.search_hnsw(index,q,efSearch=ef),cost,size)
        del index
        index,cost,size=bench.build(lambda:indexes.build_ivf_flat(xb,nlist,bench.BUILD_THREADS),f'synthetic d={dim} IVF-Flat')
        for npb in [8,16]:
            fixed('IVF-Flat',f',nlist={nlist}',f'nprobe={npb}',lambda q:indexes.search_ivf_flat(index,q,nprobe=npb),cost,size)
        del index

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');args=parser.parse_args()
    main(args.quick)
