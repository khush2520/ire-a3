"""Validate final grids, complete-query timing, and shared baseline provenance."""
import argparse,csv,math,os,re,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from scripts.make_tables import load_rows


def validate_measurements(rows, quick=False):
    expected=128 if quick else 5000
    for row in rows:
        if int(row.get('build_threads',0)) != 4:
            raise ValueError('Expected four-thread construction metadata')
        if int(row.get('timing_queries',0)) != expected:
            raise ValueError('Expected complete-query timing from the current benchmark pipeline')
    for dataset in ('SIFT','GloVe-100'):
        exact=[r for r in rows if r['experiment']=='part2' and r['dataset']==dataset and r['index']=='exact']
        baseline=next(r for r in rows if r['experiment']=='part1' and r['dataset']==dataset and 'timing=single' in r['search_params'])
        if len(exact)!=1 or exact[0]['qps']!=baseline['qps']:
            raise ValueError('Part 2 must reuse the Part 1 exact baseline unchanged')
        hnsw=[r for r in rows if r['experiment']=='part2' and r['dataset']==dataset and r['index']=='HNSW']
        actual={(int(re.search(r'(?:^|,)M=(\d+)',r['build_params']).group(1)),
                 int(r['search_params'].split('=')[1])) for r in hnsw}
        required={(m,e) for m in (8,12,16) for e in (16,32,64,128)}
        extension={(24,e) for e in (64,128,256,512)} if dataset=='GloVe-100' and not quick else set()
        allowed=[required|{(24,e) for e in (64,128,256,512)[:k]} for k in range(1,5)] if extension else []
        if actual not in [required,*allowed]:
            raise ValueError('Incomplete requested HNSW grid')
        pq=[r for r in rows if r['experiment']=='part2' and r['dataset']==dataset and r['index']=='IVF-PQ']
        ms={int(re.search(r'(?:^|,)m=(\d+)',r['build_params']).group(1)) for r in pq}
        if ms!=({32,64} if dataset=='SIFT' else {25,50}):
            raise ValueError('PQ measurements do not match requested code sizes')


def validate(path,quick=False):
    rows=load_rows(path);validate_measurements(rows,quick)
    counts=Counter(r['experiment'] for r in rows)
    extra=sum(r['experiment']=='part2' and r['dataset']=='GloVe-100' and r['index']=='HNSW' and r['build_params']=='M=24,efC=200' for r in rows)
    if counts!={'part1':4,'part2':82+extra,'part3':60,'part4':20}:
        raise ValueError(f'Incomplete experiment counts: {dict(counts)}')
    keys=[tuple(r[k] for k in ['experiment','dataset','index','build_params','search_params']) for r in rows]
    if len(set(keys))!=len(keys): raise ValueError('Duplicate configurations')
    for r in rows:
        if not (0<=r['recall']<=1 and math.isfinite(r['qps']) and r['qps']>0):
            raise ValueError('Invalid recall/QPS')
        if r['index']=='exact' and r['recall']!=1.0: raise ValueError('Exact recall is not 1')
        if r['index']!='exact' and r['experiment'] in {'part2','part3'}:
            if int(r['tune_timing_queries'])!=(128 if quick else 5000):
                raise ValueError('Approximate tuning timing uses a partial split')
    if not quick:
        exact1=next(r for r in rows if r['experiment']=='part1' and r['dataset']=='SIFT' and 'timing=single' in r['search_params'])
        exact3=next(r for r in rows if r['experiment']=='part3' and r['index']=='exact' and 'N=1000000,' in r['build_params'])
        if exact1['qps']!=exact3['qps']: raise ValueError('Part 3 exact reference differs from Part 1')
    print(f'VALID: {len(rows)} rows; complete grids and query sets; shared exact baseline; no duplicate settings.')
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('csv',type=Path);parser.add_argument('--quick',action='store_true')
    args=parser.parse_args();validate(args.csv,args.quick)
