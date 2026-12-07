"""Sequence-type interface concordance with explicit copy completeness.

All contacts and weights are estimated from the public candidate pool. They are
not native interface weights and never use an experimental structure.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import erf

from structure import target_info


def pool_interfaces(job):
    root,work,cid=job
    import pandas as pd
    started=time.monotonic();info=target_info(root,cid)
    frame=pd.read_csv(work/'features'/(cid+'.csv'))
    matrices=[sparse.load_npz(p) for p in sorted((work/'chunks'/cid).glob('*.inter.npz'))]
    X=sparse.vstack(matrices,format='csr').astype(float);N=X.shape[0];L=info['L']
    row=np.repeat(np.arange(N),np.diff(X.indptr));col=X.indices
    ga=col//L;gb=col%L;ta=np.searchsorted(info['offsets'][1:],ga,side='right')
    tb=np.searchsorted(info['offsets'][1:],gb,side='right')
    types=np.repeat(np.arange(len(info['lengths'])),info['mult'])
    lengths=np.repeat(info['lengths'],info['mult']);offsets=np.r_[0,np.cumsum(lengths)]
    copy_pairs=[(a,b,int(types[a]),int(types[b])) for a in range(len(types)) for b in range(a+1,len(types))]
    counts=[]
    for path in sorted((work/'chunks'/cid).glob('*.cb.npy')):
        block=np.load(path,mmap_mode='r',allow_pickle=False)
        for cb in block:
            trees=[cKDTree(cb[offsets[c]:offsets[c+1]]) for c in range(len(types))]
            counts.append([trees[a].count_neighbors(trees[b],8) for a,b,_,_ in copy_pairs])
    counts=np.asarray(counts,float)
    parts=[];feature_rows=[]
    for a in range(len(info['lengths'])):
        for b in range(a,len(info['lengths'])):
            copies=[i for i,(_,_,x,y) in enumerate(copy_pairs) if (x,y)==(a,b)]
            if not copies:continue
            cp=counts[:,copies];ncc=(cp>=5).sum(1);present=ncc>0
            if present.mean()<.15:continue
            sel=(ta==a)&(tb==b)
            rr=row[sel];cc=col[sel]
            _,compact=np.unique(cc,return_inverse=True)
            A=sparse.csr_matrix((np.ones(len(rr)),(rr,compact)),shape=(N,int(compact.max()+1) if len(compact) else 1))
            sizes=np.asarray(A.sum(1)).ravel();valid=sizes>0
            nv=int(valid.sum());inv=np.zeros(N);inv[valid]=1/np.sqrt(sizes[valid])
            if nv>1:
                meanunit=np.asarray(A.T@inv).ravel();s=inv*np.asarray(A@meanunit).ravel()
                conv=float((s[valid].sum()-nv)/(nv*(nv-1)))
            else:conv=0.
            frequency=np.asarray(A.sum(0)).ravel()/max(1,nv);stable=frequency>=.5
            if stable.any():precision=np.asarray(A@stable.astype(float)).ravel()/np.maximum(1,sizes)
            else:precision=np.ones(N)
            median=float(np.median(precision[present])) if present.any() else 1.
            mode=np.clip(precision/max(.001,median),0,1.25);mode[~present]=1.
            ref=max(1,float(np.percentile(ncc[present],99))) if len(copies)>=3 and present.any() else float(len(copies))
            comp=np.minimum(1,ncc/max(1,ref))
            formed=cp[cp>=5];c_hat=float(np.median(formed)) if len(formed) else 1.
            parts.append(dict(type_a=a,type_b=b,concordance=conv,weight=ref*c_hat,
                ref_copies=ref,median_contacts=c_hat,frac_present=float(present.mean())))
            feature_rows.append(np.column_stack([comp,mode]))
    values=np.stack(feature_rows,axis=1) if feature_rows else np.zeros((N,0,2))
    radius=frame.chain_rg_mean.to_numpy(float);spread=frame.centroid_spread.to_numpy(float)
    sigma=np.sqrt(2*radius**2+spread**2)/np.sqrt(3)
    z=5/(sigma*np.sqrt(2)+1e-9)
    accidental=np.clip(erf(z)-2/np.sqrt(np.pi)*z*np.exp(-np.minimum(z*z,50)),0,1)
    out=work/'interfaces';out.mkdir(exist_ok=True)
    np.savez_compressed(out/(cid+'.npz'),values=values,
        parts=np.asarray(json.dumps(parts)),accidental_contacts=accidental,
        collapsed=frame.collapsed.to_numpy(bool),candidate_ids=frame.candidate_id.to_numpy(str))
    record=dict(complex_id=cid,models=N,interfaces=len(parts),parts=parts,
                wall_seconds=time.monotonic()-started,experimental_contacts_used=False)
    (out/(cid+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    print('Interfaces',json.dumps({k:v for k,v in record.items() if k!='parts'}),flush=True)
    return record


def run_interfaces(root,work,workers=30,pools=None):
    ids=pools or [p.stem for p in sorted((work/'features').glob('C??.csv'))]
    started=time.monotonic();records=[]
    with ProcessPoolExecutor(max_workers=min(8,workers)) as executor:
        for future in as_completed([executor.submit(pool_interfaces,(root,work,c)) for c in ids]):
            records.append(future.result())
    result=dict(wall_seconds=time.monotonic()-started,pools=len(records),per_complex=records)
    (work/'interface_run.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restored',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=30)
    args=parser.parse_args()
    run_interfaces(args.restored,args.work,args.workers)
