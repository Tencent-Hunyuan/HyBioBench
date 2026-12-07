"""Reproducible alignment statistics and regularized covariance couplings.

Only supplied A3Ms are read. Lowercase insertions are removed from aligned
columns, paired rows remain matched, and subsampling uses sequence contents.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.linalg import cholesky,solve_triangular
from scipy.spatial.distance import cdist

from structure import fasta,target_info

TABLE=np.full(256,20,np.uint8)
for i,letter in enumerate('ACDEFGHIKLMNPQRSTVWY'):TABLE[ord(letter)]=i


def read_a3m(path):
    sequences=[];letters=[]
    for line in Path(path).read_text().splitlines():
        if line.startswith('>'):
            if letters:sequences.append(''.join(letters));letters=[]
        elif line and not line.startswith('#'):
            letters.append(''.join(c for c in line if not c.islower() and c!='.'))
    if letters:sequences.append(''.join(letters))
    if not sequences:raise ValueError('empty A3M')
    length=len(sequences[0])
    if any(len(s)!=length for s in sequences):raise ValueError('A3M aligned columns differ')
    return TABLE[np.frombuffer(''.join(sequences).encode('ascii'),dtype=np.uint8)].reshape(len(sequences),length)


def coupling_job(job):
    root,out,key,paths,lengths=job
    path=out/(key+'.npz')
    if path.exists():return dict(key=key,reused=True)
    started=time.monotonic();arrays=[read_a3m(root/p) for p in paths]
    if len({len(a) for a in arrays})!=1:raise ValueError('paired MSA row counts differ')
    keep=np.ones(len(arrays[0]),bool)
    for a in arrays:keep&=np.mean(a<20,axis=1)>.35
    a=np.concatenate([x[keep] for x in arrays],axis=1)
    original=len(a);L=sum(lengths)
    if a.shape[1]!=L:raise ValueError('MSA/full sequence length mismatch')
    a=np.unique(a,axis=0);unique=len(a);maximum=512 if L<1400 else 256
    if len(a)>maximum:
        digest=np.asarray([int.from_bytes(hashlib.blake2b(row.tobytes(),digest_size=8).digest(),'little') for row in a],np.uint64)
        a=a[np.argsort(digest,kind='stable')[:maximum]]
    N=len(a)
    if N<2:
        score=np.zeros((L,L),np.float32);coverage=(a<20).mean(0) if N else np.zeros(L)
        entropy=np.zeros(L);neff=0.
    else:
        sites=np.unique(np.linspace(0,L-1,min(128,L)).astype(int))
        distance=cdist(a[:,sites],a[:,sites],metric='hamming')
        weight=1/np.maximum((distance<.2).sum(1),1);neff=float(weight.sum());weight/=weight.sum()
        frequency=np.asarray([weight@(a==k) for k in range(21)],np.float32).T
        entropy=-np.sum(frequency*np.log(frequency+1e-8),axis=1)/np.log(21)
        coverage=weight@(a<20)
        centered=(a[:,:,None]==np.arange(21,dtype=np.uint8)).astype(np.float32)-frequency
        centered*=np.sqrt(weight[:,None,None]).astype(np.float32)
        z=centered.reshape(N,-1);ridge=.15
        gram=z@z.T/ridge;gram.flat[::N+1]+=1
        lower=cholesky(gram,lower=True,check_finite=False)
        q=solve_triangular(lower,z,lower=True,check_finite=False)/ridge
        q=q.reshape(N,L,21);q-=q.mean(2,keepdims=True);q=q[:,:,:20].copy().reshape(N,L*20)
        score=np.zeros((L,L),np.float32)
        for i in range(0,L,96):
            ni=min(96,L-i);qi=q[:,20*i:20*(i+ni)]
            for j in range(i,L,96):
                nj=min(96,L-j);qj=q[:,20*j:20*(j+nj)]
                c=(qi.T@qj).reshape(ni,20,nj,20)
                s=np.sqrt(np.sum(c*c,axis=(1,3)))
                score[i:i+ni,j:j+nj]=s;score[j:j+nj,i:i+ni]=s.T
        np.fill_diagonal(score,0);row=score.mean(0)
        score-=np.outer(row,row)/max(1e-12,float(score.mean()))
        score*=np.sqrt(coverage[:,None]*coverage[None,:])
    np.savez_compressed(path,score=score,coverage=coverage,entropy=entropy,
        neff=neff,original_rows=original,unique_rows=unique,used_rows=N,lengths=lengths)
    record=dict(key=key,length=L,original_rows=original,unique_rows=unique,
        used_rows=N,neff=neff,wall_seconds=time.monotonic()-started)
    print('MSA',json.dumps(record),flush=True)
    return record


def jobs(root,out):
    chains=list(csv.DictReader((root/'msa/chains.csv').open()))
    unique={r['sequence_id']:r for r in chains};work=[]
    for uid,r in sorted(unique.items()):
        work.append((root,out,uid,[r['unpaired_a3m_path']],[int(r['sequence_length'])]))
    by_pool={}
    for r in chains:by_pool.setdefault(r['pool_id'],{})[r['sequence_id']]=r
    for cid,rows in sorted(by_pool.items()):
        ids=sorted(rows)
        for i,a in enumerate(ids):
            for b in ids[i+1:]:
                x,y=rows[a],rows[b]
                if x['paired_a3m_path'] and y['paired_a3m_path']:
                    work.append((root,out,cid+'_'+a+'_'+b,
                        [x['paired_a3m_path'],y['paired_a3m_path']],
                        [int(x['sequence_length']),int(y['sequence_length'])]))
    return work


def run_msa(root,work,workers=4):
    out=work/'msa';out.mkdir(exist_ok=True);started=time.monotonic();records=[]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for future in as_completed([executor.submit(coupling_job,job) for job in jobs(root,out)]):
            records.append(future.result())
    result=dict(wall_seconds=time.monotonic()-started,alignments=len(records),records=records,
                external_queries=0,labels_used=False)
    (work/'msa_run.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def support_pool(root,work,cid):
    import pandas as pd
    info=target_info(root,cid);L=info['L'];frame=pd.read_csv(work/'features'/(cid+'.csv'))
    chains=list(csv.DictReader((root/'msa/chains.csv').open()))
    entries=dict(fasta(root/'sequences'/(cid+'.fasta')))
    by_sequence={entries[r['chain_id']]:r for r in chains if r['pool_id']==cid}
    maps=[by_sequence[s] for s in info['sequences']]
    intra=np.zeros((L,L),np.float32);inter=np.zeros_like(intra)
    eligible_intra=np.zeros((L,L),bool);eligible_inter=np.zeros_like(eligible_intra)
    entropy=np.zeros(L);coverage=np.zeros(L);neff=[]
    for t,r in enumerate(maps):
        d=np.load(work/'msa'/(r['sequence_id']+'.npz'),allow_pickle=False)
        sl=slice(info['offsets'][t],info['offsets'][t+1]);n=int(info['lengths'][t])
        p=np.arange(n);eligible=(p[:,None]<p[None,:]-5)&(d['coverage'][:,None]>.3)&(d['coverage'][None,:]>.3)
        intra[sl,sl]=d['score'];eligible_intra[sl,sl]=eligible
        entropy[sl]=d['entropy'];coverage[sl]=d['coverage'];neff.append(float(d['neff'])/n)
        if info['mult'][t]>1:inter[sl,sl]=d['score'];eligible_inter[sl,sl]=eligible
    ec=[]
    for a in range(len(maps)):
        for b in range(a+1,len(maps)):
            ua,ub=maps[a]['sequence_id'],maps[b]['sequence_id'];lo,hi=sorted((ua,ub))
            path=work/'msa'/(cid+'_'+lo+'_'+hi+'.npz')
            if not path.exists():continue
            d=np.load(path,allow_pickle=False);nlo=int(d['lengths'][0])
            c=d['score'][:nlo,nlo:];c=c if ua==lo else c.T
            sa=slice(info['offsets'][a],info['offsets'][a+1]);sb=slice(info['offsets'][b],info['offsets'][b+1])
            inter[sa,sb]=c;inter[sb,sa]=c.T
            valid=(coverage[sa,None]>.3)&(coverage[None,sb]>.3)
            eligible_inter[sa,sb]=valid
            vals=c[valid]
            if vals.size>20:
                med=float(np.median(vals));scale=max(1e-6,float(np.quantile(vals,.95)-med))
                ec.append(float(np.clip((np.quantile(vals,.999)-med)/scale/10,0,1)))
    features={}
    for name,score,eligible in (('intra',intra,eligible_intra),('inter',inter,eligible_inter)):
        X=sparse.vstack([sparse.load_npz(p) for p in sorted((work/'chunks'/cid).glob('*.'+name+'.npz'))],format='csr').astype(float)
        X.data[:]=1.;count=np.asarray(X.sum(1)).ravel();vals=score[eligible]
        med=float(np.median(vals)) if len(vals)>10 else 0.
        scale=max(1e-6,float(np.quantile(vals,.95)-med)) if len(vals)>10 else 1.
        z=np.clip((score-med)/scale,-3,20);z[~eligible]=0
        nvalid=np.asarray(X@eligible.ravel().astype(float)).ravel()
        features['msa_'+name+'_score']=np.asarray(X@z.ravel()).ravel()/np.maximum(1,nvalid)
        features['msa_'+name+'_coverage']=nvalid/np.maximum(1,count)
        pairentropy=(entropy[:,None]+entropy[None,:])/2
        features['msa_'+name+'_entropy']=np.asarray(X@pairentropy.ravel()).ravel()/np.maximum(1,count)
    features['msa_neff_per_res']=np.full(len(frame),float(np.mean(neff)))
    features['msa_interface_signal']=np.full(len(frame),float(np.mean(ec)) if ec else 0.)
    frame=pd.concat([frame,pd.DataFrame(features)],axis=1)
    frame.to_csv(work/'features'/(cid+'.csv'),index=False)
    return dict(complex_id=cid,models=len(frame),msa_features=len(features))
