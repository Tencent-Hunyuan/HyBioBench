"""Unlabeled contact consensus and chain-matched representative geometry."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from structure import extract, target_info

CONTEXT={}


def _write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def extract_batch(job):
    root,work,cid,block,records=job
    directory=work/'chunks'/cid;directory.mkdir(parents=True,exist_ok=True)
    done=directory/f'{block:04d}.json'
    if done.exists():return json.loads(done.read_text())
    info=CONTEXT.setdefault(cid,target_info(root,cid));started=time.monotonic()
    rows=[];keys=[];values=[];offset=[0];ikeys=[];ivals=[];ioffset=[0];cas=[];cbs=[]
    for row in records:
        features,k,v,ik,iv,ca,cb,types=extract(root/row['structure_path'],info)
        # Geometry arrays group copies by full sequence type. Copy order is
        # resolved in matching; contact keys have already pooled the copies.
        order=np.concatenate([np.flatnonzero(np.repeat(types,[int(info['lengths'][t]) for t in types])==t)
                              for t in range(len(info['sequences']))])
        cas.append(ca[order]);cbs.append(cb[order]);keys.append(k);values.append(v);offset.append(offset[-1]+len(k))
        ikeys.append(ik);ivals.append(iv);ioffset.append(ioffset[-1]+len(ik))
        rows.append(dict(complex_id=cid,candidate_id=row['candidate_id'],**features))
    _write_csv(directory/f'{block:04d}.csv',rows)
    def csr(kk,vv,oo):
        return sparse.csr_matrix((np.concatenate(vv),np.concatenate(kk),np.asarray(oo)),
                                 shape=(len(records),info['L']**2))
    sparse.save_npz(directory/f'{block:04d}.inter.npz',csr(keys,values,offset))
    sparse.save_npz(directory/f'{block:04d}.intra.npz',csr(ikeys,ivals,ioffset))
    np.save(directory/f'{block:04d}.ca.npy',np.asarray(cas,np.float32),allow_pickle=False)
    np.save(directory/f'{block:04d}.cb.npy',np.asarray(cbs,np.float32),allow_pickle=False)
    record=dict(complex_id=cid,block=block,models=len(rows),wall_seconds=time.monotonic()-started)
    done.write_text(json.dumps(record)+'\n')
    return record


def physical_weights(frame):
    return np.maximum(1e-8,np.exp(
        -8*np.maximum(0,frame.bad_ca_bond.to_numpy()-.02)
        -.12*np.maximum(0,frame.ca_degree_mean.to_numpy()-20)
        -.1*np.maximum(0,frame.ca_inter_10.to_numpy()-4)
        -.025*np.maximum(0,frame.copy_rmsd_mean.to_numpy()-.5)))


def reference_index(frame,strength,work=None):
    tied=np.flatnonzero(strength>=strength.max()-1e-10)
    columns=['bad_ca_bond','heavy_inter_2','heavy_intra_clash','interface_charge_repulsion',
             'ca_intra_8','ca_inter_8','interface_hydrophobic_fraction','copy_rmsd_mean','rg_scaled_mean']
    descriptors=[tuple(round(float(frame.iloc[i][c]),6) for c in columns) for i in tied]
    best=min(descriptors)
    selected=[int(i) for i,d in zip(tied,descriptors) if d==best]
    if len(selected)==1 or work is None:return selected[0]
    # Break descriptor ties using an unlabeled, rigid-motion-invariant
    # coordinate fingerprint instead of candidate ID or input row position.
    cid=str(frame.complex_id.iloc[0]);fingerprints=[]
    for index in selected:
        block,local=divmod(index,64)
        ca=np.load(work/'chunks'/cid/f'{block:04d}.ca.npy',mmap_mode='r',allow_pickle=False)[local].astype(float)
        radii=np.sort(np.round(np.linalg.norm(ca-ca.mean(0),axis=1),3))
        fingerprints.append(hashlib.sha256(radii.astype('<f8').tobytes()).digest())
    return selected[min(range(len(selected)),key=lambda i:fingerprints[i])]


def contact_consensus(frame,X,prefix,weight,work=None):
    X=X.astype(np.float64);binary=X.copy();binary.data[:]=1
    n=X.shape[0];count=np.asarray(binary.sum(1)).ravel()
    probability=np.asarray(binary.T@weight/weight.sum()).ravel()
    total=float(probability.sum());dot=np.asarray(binary@probability).ravel()
    norm=float(np.linalg.norm(probability));features={}
    features[prefix+'_dice']=2*dot/np.maximum(1,count+total)
    features[prefix+'_precision']=dot/np.maximum(1,count)
    features[prefix+'_recall']=dot/max(1,total)
    features[prefix+'_cosine']=dot/(np.maximum(1,np.sqrt(count))*max(1,norm))
    features[prefix+'_pool_agreement']=np.full(n,np.sum(probability**2)/max(1,total))
    mean=np.asarray(X.T@weight/weight.sum()).ravel()
    rownorm=np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    features[prefix+'_multiplicity_cosine']=np.asarray(X@mean).ravel()/(np.maximum(1,rownorm)*max(1,float(np.linalg.norm(mean))))
    unit=binary.multiply(1/np.maximum(1,np.sqrt(count))[:,None]).tocsr()
    meanunit=np.asarray(unit.T@weight/weight.sum()).ravel()
    features[prefix+'_mean_cosine']=np.asarray(unit@meanunit).ravel()
    ref=reference_index(frame,features[prefix+'_cosine']*weight**.1,work)
    rb=binary.getrow(ref);hits=np.asarray(binary@rb.T.toarray().ravel()).ravel()
    rc=float(rb.sum())
    features[prefix+'_ref_dice']=2*hits/np.maximum(1,count+rc)
    features[prefix+'_ref_recall']=hits/max(1,rc)
    features[prefix+'_ref_precision']=hits/np.maximum(1,count)
    for threshold in (.25,.5,.75,.9):
        stable=probability>threshold;hit=np.asarray(binary@stable.astype(float)).ravel()
        features[prefix+f'_stable{threshold}_recall']=hit/max(1,int(stable.sum()))
        features[prefix+f'_stable{threshold}_precision']=hit/np.maximum(1,count)
    return features,ref


def build_pool(work,cid):
    import pandas as pd
    directory=work/'chunks'/cid;frames=[];inter=[];intra=[];started=time.monotonic()
    for path in sorted(directory.glob('*.csv')):
        if not path.with_suffix('.json').exists():continue
        frames.append(pd.read_csv(path));inter.append(sparse.load_npz(path.with_suffix('.inter.npz')))
        intra.append(sparse.load_npz(path.with_suffix('.intra.npz')))
    frame=pd.concat(frames,ignore_index=True);X=sparse.vstack(inter,format='csr');I=sparse.vstack(intra,format='csr')
    weight=physical_weights(frame);features={};refs={}
    for name,matrix,w in (('inter',X,np.ones(len(frame))),('w_inter',X,weight),
                          ('intra',I,np.ones(len(frame))),('w_intra',I,weight)):
        local,ref=contact_consensus(frame,matrix,name,w,work);features.update(local);refs[name]=ref
    frame=pd.concat([frame,pd.DataFrame(features)],axis=1)
    # A per-interface reliability view prevents many strong copies of one
    # interface from disguising another absent or unconverged interface.
    destination=work/'features';destination.mkdir(exist_ok=True)
    frame.to_csv(destination/(cid+'.csv'),index=False)
    record=dict(complex_id=cid,models=len(frame),refs=refs,wall_seconds=time.monotonic()-started)
    (destination/(cid+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    return record


def align(x,y):
    xm=x.mean(0);ym=y.mean(0);u,_,v=np.linalg.svd((x-xm).T@(y-ym))
    u[:,-1]*=np.sign(np.linalg.det(u@v));rotation=u@v
    return rotation,ym-xm@rotation


def geometry_context(info,ca,cb):
    lengths=np.repeat(info['lengths'],info['mult']).astype(int)
    types=np.repeat(np.arange(len(info['lengths'])),info['mult'])
    offsets=np.r_[0,np.cumsum(lengths)];slices=[slice(offsets[i],offsets[i+1]) for i in range(len(lengths))]
    chains=[ca[s].astype(float) for s in slices];beta=[cb[s].astype(float) for s in slices]
    sample=[np.unique(np.linspace(0,n-1,min(48,n)).astype(int)) for n in lengths]
    edges=[]
    for a in range(len(chains)):
        for b in range(a+1,len(chains)):
            # Native-contact-like geometry uses public representative heavy
            # residue proxies only. No experimental structure is provided.
            p=cKDTree(beta[a]).sparse_distance_matrix(cKDTree(beta[b]),8,output_type='ndarray')
            if len(p)<4:continue
            i=p['i'].astype(int);j=p['j'].astype(int);ui=np.unique(i);uj=np.unique(j)
            edges.append((a,b,i,j,ui,uj,np.concatenate([chains[a][ui],chains[b][uj]])))
    return dict(lengths=lengths,types=types,slices=slices,chains=chains,beta=beta,
                sample=sample,sampled=[x[s] for x,s in zip(chains,sample)],edges=edges)


def chain_matching(ca,ctx):
    sampled=[ca[sl][sample].astype(float) for sl,sample in zip(ctx['slices'],ctx['sample'])]
    types=ctx['types'];anchor=types[int(np.argmax(ctx['lengths']))];choices=np.flatnonzero(types==anchor)
    best=None;bestloss=float('inf')
    # Large symmetric assemblies use all receptor choices against one reference
    # anchor, followed by whole-assembly refinement. Small assemblies enumerate
    # every anchor pair.
    refchoices=choices if len(choices)<=8 else choices[:1]
    for a in choices:
        for b in refchoices:
            rotation,translation=align(sampled[a],ctx['sampled'][b]);permutation=np.zeros(len(types),int)
            for iteration in range(3):
                for typ in np.unique(types):
                    copies=np.flatnonzero(types==typ)
                    xx=np.asarray([sampled[c] for c in copies]);yy=np.asarray([ctx['sampled'][c] for c in copies])
                    cost=np.mean(np.sum((xx[:,None]@rotation+translation-yy[None,:])**2,axis=3),axis=2)
                    ii,jj=linear_sum_assignment(cost);permutation[copies[ii]]=copies[jj]
                xx=np.concatenate(sampled);yy=np.concatenate([ctx['sampled'][permutation[c]] for c in range(len(types))])
                rotation,translation=align(xx,yy)
            loss=float(np.mean(np.sum((xx@rotation+translation-yy)**2,axis=1)))
            if loss<bestloss:bestloss=loss;best=permutation.copy()
    return np.argsort(best)


def geometry_one(ca,cb,ctx):
    reverse=chain_matching(ca,ctx)
    chains=[ca[ctx['slices'][c]].astype(float) for c in reverse]
    beta=[cb[ctx['slices'][c]].astype(float) for c in reverse]
    transforms=[align(x,y) for x,y in zip(chains,ctx['chains'])]
    fnat=[];irms=[];lrms=[];quality=[];weights=[]
    for a,b,i,j,ui,uj,reference in ctx['edges']:
        recovered=float(np.mean(np.sum((beta[a][i]-beta[b][j])**2,axis=1)<64))
        x=np.concatenate([chains[a][ui],chains[b][uj]]);r,t=align(x,reference)
        ir=float(np.sqrt(np.mean(np.sum((x@r+t-reference)**2,axis=1))))
        receptor=a if len(chains[a])>=len(chains[b]) else b;ligand=b if receptor==a else a
        r,t=transforms[receptor];lr=float(np.sqrt(np.mean(np.sum((chains[ligand]@r+t-ctx['chains'][ligand])**2,axis=1))))
        fnat.append(recovered);irms.append(ir);lrms.append(lr);weights.append(len(i))
        quality.append((recovered+1/(1+(ir/1.5)**2)+1/(1+(lr/8.5)**2))/3)
    out={}
    for name,values in (('fnat',fnat),('irmsd',irms),('lrmsd',lrms),('relative_dockq',quality)):
        if not values:values=[0 if name in ('fnat','relative_dockq') else 100];weights=[1]
        out['geom_'+name+'_mean']=float(np.mean(values));out['geom_'+name+'_weighted']=float(np.average(values,weights=weights))
        out['geom_'+name+'_min']=float(np.min(values))
    local=[]
    for x,y,(r,t) in zip(chains,ctx['chains'],transforms):
        local.append(np.sqrt(np.mean(np.sum((x@r+t-y)**2,axis=1))))
    out['geom_local_rmsd_mean']=float(np.mean(local));out['geom_local_rmsd_max']=float(np.max(local))
    return out


def geometry_batch(job):
    root,work,cid,block,ref=job
    import pandas as pd
    dest=work/'geometry'/cid;dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'{block:04d}.csv'
    if path.exists():return dict(complex_id=cid,block=block,reused=True)
    started=time.monotonic();directory=work/'chunks'/cid
    key=('geometry',cid,ref)
    if key not in CONTEXT:
        rb,ri=divmod(ref,64)
        refca=np.load(directory/f'{rb:04d}.ca.npy',allow_pickle=False)[ri]
        refcb=np.load(directory/f'{rb:04d}.cb.npy',allow_pickle=False)[ri]
        CONTEXT[key]=geometry_context(target_info(root,cid),refca,refcb)
    ctx=CONTEXT[key];ca=np.load(directory/f'{block:04d}.ca.npy',mmap_mode='r',allow_pickle=False)
    cb=np.load(directory/f'{block:04d}.cb.npy',mmap_mode='r',allow_pickle=False)
    ids=pd.read_csv(directory/f'{block:04d}.csv',usecols=['complex_id','candidate_id'])
    rows=[geometry_one(a,b,ctx) for a,b in zip(ca,cb)]
    pd.concat([ids,pd.DataFrame(rows)],axis=1).to_csv(path,index=False)
    return dict(complex_id=cid,block=block,models=len(rows),wall_seconds=time.monotonic()-started)


def run_features(data,root,work,workers=30,pools=None,geometry=True):
    import pandas as pd
    work.mkdir(parents=True,exist_ok=True)
    models=pd.read_csv(data/'public_models.csv',dtype=str)
    if pools:models=models[models.complex_id.isin(pools)]
    jobs=[];by_pool={}
    for cid,frame in models.groupby('complex_id',sort=True):
        rows=frame.to_dict('records');by_pool[cid]=rows
        for b,start in enumerate(range(0,len(rows),64)):
            jobs.append((root,work,cid,b,rows[start:start+64]))
    jobs.sort(key=lambda x:(x[2] not in {'C11','C23','C35'},x[3],x[2]))
    started=time.monotonic();completed=[]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures=[executor.submit(extract_batch,job) for job in jobs]
        for i,future in enumerate(as_completed(futures),1):
            record=future.result();completed.append(record)
            if i%40==0 or record['block']==0:
                print('Extract',i,'/',len(jobs),round(time.monotonic()-started,2),json.dumps(record),flush=True)
    feature_seconds=time.monotonic()-started
    consensus=[]
    for cid in sorted(by_pool):
        record=build_pool(work,cid);consensus.append(record);print('Consensus',json.dumps(record),flush=True)
    geometry_records=[];geo_started=time.monotonic()
    if geometry:
        tasks=[]
        for record in consensus:
            for b in range((record['models']+63)//64):
                tasks.append((root,work,record['complex_id'],b,record['refs']['w_inter']))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for i,future in enumerate(as_completed([executor.submit(geometry_batch,job) for job in tasks]),1):
                record=future.result();geometry_records.append(record)
                if i%80==0:print('Geometry',i,'/',len(tasks),round(time.monotonic()-geo_started,2),flush=True)
        for cid in sorted(by_pool):
            frame=pd.read_csv(work/'features'/(cid+'.csv'))
            geo=pd.concat([pd.read_csv(p) for p in sorted((work/'geometry'/cid).glob('*.csv'))],ignore_index=True)
            frame.merge(geo,on=['complex_id','candidate_id'],validate='one_to_one').to_csv(work/'features'/(cid+'.csv'),index=False)
    record=dict(models=len(models),pools=len(by_pool),workers=workers,wall_seconds=time.monotonic()-started,
        structural_wall_seconds=feature_seconds,consensus_wall_seconds=sum(r['wall_seconds'] for r in consensus),
        geometry_wall_seconds=time.monotonic()-geo_started if geometry else 0,
        feature_batches=completed,consensus=consensus,geometry_batches=geometry_records,
        labels_used=False)
    (work/'feature_run.json').write_text(json.dumps(record,indent=2)+'\n')
    return record
