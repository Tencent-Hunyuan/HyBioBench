"""Order-independent full-PDB parsing and bounded physical/contact descriptors.

Coordinates come from the restored public PDBs at their original precision.
Contact keys use full sequence types and residue positions, never chain names or
candidate identifiers.  Identical sequence copies are exchangeable.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

AA3 = dict(zip(
    'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE UNK'.split(),
    'ARNDCQEGHILKMFPSTWYVMX'))
AA = 'ACDEFGHIKLMNPQRSTVWYX'
HYDRO = np.asarray([1.8,2.5,-3.5,-3.5,2.8,-.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-.8,-.7,4.2,-.9,-1.3,0])
CHARGE = np.asarray([0,0,-1,-1,0,0,.2,0,1,0,0,0,0,0,1,0,0,0,0,0,0])
_LAYOUTS = {}


def fasta(path):
    entries=[]; header=None; letters=[]
    for line in Path(path).read_text().splitlines():
        if line.startswith('>'):
            if header is not None:entries.append((header,''.join(letters)))
            header=line[1:].split()[0];letters=[]
        else:letters.append(line.strip())
    if header is not None:entries.append((header,''.join(letters)))
    return entries


def target_info(root,cid):
    entries=fasta(root/'sequences'/(cid+'.fasta'))
    sequences=sorted({s for _,s in entries})
    lengths=np.asarray([len(s) for s in sequences],dtype=np.int64)
    mult=np.asarray([sum(s==q for _,s in entries) for q in sequences])
    offsets=np.r_[0,np.cumsum(lengths)]
    letters=np.asarray([AA.index(a) if a in AA else 20 for s in sequences for a in s])
    return dict(cid=cid,sequences=sequences,lengths=lengths,mult=mult,offsets=offsets,
                letters=letters,L=int(lengths.sum()),nres=sum(len(s) for _,s in entries),
                nchains=len(entries))


def _column(block,start,end):
    return block[:,start:end].copy().view(f'S{end-start}').ravel()


def atom_block(raw):
    chunks=[]
    for chunk in raw.split(b'TER\n'):
        if chunk.startswith(b'ATOM  ') and len(chunk)%79==0:
            b=np.frombuffer(chunk,dtype='S1').reshape(-1,79)
            if np.all(b[:,78]==b'\n'):chunks.append(b)
    if chunks and sum(len(b) for b in chunks)==raw.count(b'ATOM  '):return np.concatenate(chunks)
    lines=[line for line in raw.splitlines() if line.startswith(b'ATOM  ')]
    if not lines:raise ValueError('PDB has no ATOM records')
    return np.frombuffer(b''.join(line[:78].ljust(78,b' ')+b'\n' for line in lines),dtype='S1').reshape(-1,79)


def _layout(block,info):
    names=_column(block,12,16);resnames=_column(block,17,20)
    chains=_column(block,21,22);resseq=_column(block,22,26).astype(np.int32)
    icode=_column(block,26,27).view(np.uint8)
    alt=_column(block,16,17);valid=(alt==b' ')|(alt==b'A')
    ca=[];cb=[];gid=[];instance=[];types=[];chain_ca=[]
    atom_gid=np.full(len(block),-1,np.int32);atom_chain=np.full(len(block),-1,np.int16)
    for chain in np.unique(chains):
        sel=np.flatnonzero((chains==chain)&valid)
        csel=sel[names[sel]==b' CA ']
        csel=csel[np.lexsort((icode[csel],resseq[csel]))]
        rkeys=resseq[csel].astype(np.int64)*256+icode[csel]
        # Deterministically prefer blank altloc where an A record is also present.
        if len(np.unique(rkeys))!=len(rkeys):
            csel=csel[np.lexsort((alt[csel],rkeys))]
            rkeys=resseq[csel].astype(np.int64)*256+icode[csel]
            _,unique=np.unique(rkeys,return_index=True);csel=csel[unique];rkeys=rkeys[unique]
        seq=''.join(AA3.get(a.decode().strip(),'X') for a in resnames[csel])
        if seq not in info['sequences']:
            raise ValueError(f'full chain sequence mismatch in {info["cid"]}: {len(seq)} residues')
        typ=info['sequences'].index(seq);ci=len(types);types.append(typ)
        local=np.arange(len(csel));bsel=csel.copy()
        akeys=resseq[sel].astype(np.int64)*256+icode[sel]
        loc=np.searchsorted(rkeys,akeys);good=loc<len(rkeys)
        good[good]&=rkeys[loc[good]]==akeys[good]
        vs,vl=sel[good],loc[good]
        atom_gid[vs]=info['offsets'][typ]+vl;atom_chain[vs]=ci
        cbmask=names[vs]==b' CB ';bsel[vl[cbmask]]=vs[cbmask]
        chain_ca.append(csel);ca.extend(csel);cb.extend(bsel)
        gid.extend(info['offsets'][typ]+local);instance.extend([ci]*len(csel))
    if Counter(types)!=Counter({i:int(m) for i,m in enumerate(info['mult'])}):
        raise ValueError('chain multiplicity mismatch')
    heavy=(atom_gid>=0)&~np.char.startswith(np.char.strip(names),b'H')
    return dict(ca=np.asarray(ca),cb=np.asarray(cb),gid=np.asarray(gid,dtype=np.int32),
                ci=np.asarray(instance,dtype=np.int16),types=np.asarray(types),
                heavy=np.flatnonzero(heavy),ag=atom_gid[heavy],ac=atom_chain[heavy],
                chain_ca=chain_ca)


def parse_pdb(path,info,raw=None):
    block=atom_block(Path(path).read_bytes() if raw is None else raw)
    identity=(info['cid'],hashlib.blake2b(block[:,:30].tobytes(),digest_size=16).digest())
    layout=_LAYOUTS.get(identity)
    if layout is None:
        layout=_layout(block,info)
        if len(_LAYOUTS)>=96:_LAYOUTS.clear()
        _LAYOUTS[identity]=layout
    xyz=block[:,30:54].copy().view('S8').reshape(-1,3).astype(np.float64)
    if not np.isfinite(xyz).all():raise ValueError('nonfinite coordinates')
    return (xyz[layout['ca']],xyz[layout['cb']],layout['gid'],layout['ci'],
            layout['types'],xyz[layout['heavy']],layout['ag'],layout['ac'])


def stats(out,name,values):
    a=np.asarray(values,dtype=np.float64)
    if not a.size:a=np.zeros(1)
    for suffix,value in zip(('mean','min','max','std','q25','q75'),
                           (a.mean(),a.min(),a.max(),a.std(),*np.quantile(a,[.25,.75]))):
        out[name+'_'+suffix]=float(value)


def keys(a,b,L):
    return np.minimum(a,b).astype(np.int64)*L+np.maximum(a,b)


def limited_pairs(x,cutoff,gid,chain,limit=2_000_000):
    """Bound enumeration for collapsed structures with a stable residue sample."""
    tree=cKDTree(x);count=(int(tree.count_neighbors(tree,cutoff))-len(x))//2
    if count<=limit:return tree.query_pairs(cutoff,output_type='ndarray'),1.0
    step=max(2,int(np.ceil(np.sqrt(count/limit))))
    keep=((gid.astype(np.uint64)*np.uint64(104729)+np.uint64(17))%np.uint64(step))==0
    chosen=np.flatnonzero(keep)
    while len(chosen)>1500 and step<128:
        step+=1;keep=((gid.astype(np.uint64)*np.uint64(104729)+np.uint64(17))%np.uint64(step))==0
        chosen=np.flatnonzero(keep)
    if len(chosen)<2:return np.empty((0,2),np.int64),1.0
    p=cKDTree(x[chosen]).query_pairs(cutoff,output_type='ndarray')
    return chosen[p],float(len(chosen)/len(x))


def extract(path,info):
    ca,cb,gid,ci,types,atoms,ag,ac=parse_pdb(path,info)
    n=len(ca);L=info['L'];nch=len(types);out={}
    hyd=HYDRO[info['letters'][gid]];charge=CHARGE[info['letters'][gid]]
    p,sample=limited_pairs(ca,12,gid,ci)
    distance=np.linalg.norm(ca[p[:,0]]-ca[p[:,1]],axis=1)
    inter=ci[p[:,0]]!=ci[p[:,1]];sep=np.abs(gid[p[:,0]]-gid[p[:,1]])
    nonlocal_=(~inter)&(sep>3);long=(~inter)&(sep>12)
    factor=max(sample**2,1e-4)
    out.update(n_chains=nch,n_types=len(info['sequences']),total_res=n,unique_res=L,
               homomer_fraction=float(info['mult'].max()/nch),coverage=n/info['nres'],
               sampled_ca=float(sample<1))
    for cutoff in (6,8,10,12):
        out[f'ca_inter_{cutoff}']=float(np.sum(inter&(distance<cutoff))/n/factor)
        out[f'ca_intra_{cutoff}']=float(np.sum(long&(distance<cutoff))/n/factor)
    degree=np.bincount(p[nonlocal_&(distance<10)].ravel(),minlength=n)/factor
    iface_degree=np.bincount(p[inter&(distance<10)].ravel(),minlength=n)/factor
    out['interface_fraction']=float(np.mean(iface_degree>0));out['intra_low_degree']=float(np.mean(degree<2))
    out['exposed_fraction']=float(np.mean(degree<5));stats(out,'ca_degree',degree)
    chainca=[];rg=[];centers=[];bonds=[];torsions=[];angles=[];copy_rmsd=[]
    for c in range(nch):
        x=ca[ci==c];chainca.append(x);center=x.mean(0);centers.append(center)
        rg.append(np.sqrt(np.mean(np.sum((x-center)**2,axis=1))))
        dx=np.diff(x,axis=0);length=np.linalg.norm(dx,axis=1);bonds.extend(length)
        if len(dx)>1:
            cos=np.sum(dx[:-1]*dx[1:],axis=1)/(length[:-1]*length[1:]+1e-8)
            angles.extend(np.degrees(np.arccos(np.clip(-cos,-1,1))))
        if len(dx)>2:
            n1=np.cross(dx[:-2],dx[1:-1]);n2=np.cross(dx[1:-1],dx[2:])
            angle=np.arctan2(np.sum(np.cross(n1,n2)*dx[1:-1]/(length[1:-1,None]+1e-8),axis=1),np.sum(n1*n2,axis=1))
            torsions.extend(np.degrees(angle))
    lengths=np.asarray([len(x) for x in chainca]);rg=np.asarray(rg);centers=np.asarray(centers)
    stats(out,'rg_scaled',rg/lengths**(1/3));stats(out,'chain_rg',rg)
    out['assembly_rg_scaled']=float(np.sqrt(np.mean(np.sum((ca-ca.mean(0))**2,axis=1)))/n**(1/3))
    out['centroid_spread']=float(np.sqrt(np.mean(np.sum((centers-centers.mean(0))**2,axis=1))))
    bonds=np.asarray(bonds);torsions=np.asarray(torsions);angles=np.asarray(angles)
    out['bad_ca_bond']=float(np.mean((bonds<3.6)|(bonds>4.0))) if len(bonds) else 0.
    out['torsion_helix']=float(np.mean((torsions>30)&(torsions<70))) if len(torsions) else 0.
    out['torsion_beta']=float(np.mean(np.abs(torsions)>130)) if len(torsions) else 0.
    out['angle_extended']=float(np.mean(angles>115)) if len(angles) else 0.
    for typ in np.unique(types):
        copies=np.flatnonzero(types==typ)
        for ia,a in enumerate(copies):
            for b in copies[ia+1:]:
                x=chainca[a]-chainca[a].mean(0);y=chainca[b]-chainca[b].mean(0)
                u,_,v=np.linalg.svd(x.T@y);u[:,-1]*=np.sign(np.linalg.det(u@v))
                copy_rmsd.append(np.sqrt(np.mean(np.sum((x@u@v-y)**2,axis=1))))
    stats(out,'copy_rmsd',copy_rmsd)
    cp,cbsample=limited_pairs(cb,10,gid,ci)
    cbd=np.linalg.norm(cb[cp[:,0]]-cb[cp[:,1]],axis=1);cross=ci[cp[:,0]]!=ci[cp[:,1]]
    for cutoff in (6,8,10):out[f'cb_inter_{cutoff}']=float(np.sum(cross&(cbd<cutoff))/n/max(cbsample**2,1e-4))
    ip=cp[cross];ids=keys(gid[ip[:,0]],gid[ip[:,1]],L)
    inter_keys,counts=np.unique(ids,return_counts=True)
    inmask=(~cross)&(np.abs(gid[cp[:,0]]-gid[cp[:,1]])>4)
    intra_keys,intra_counts=np.unique(keys(gid[cp[inmask,0]],gid[cp[inmask,1]],L),return_counts=True)
    graph=np.zeros((nch,nch),float)
    if len(ip):np.add.at(graph,(ci[ip[:,0]],ci[ip[:,1]]),1);graph+=graph.T
    out['graph_isolated_fraction']=float(np.mean(np.sum(graph>4,axis=1)==0))
    out['graph_edges_per_chain']=float(np.sum(np.triu(graph>4,1))/nch)
    out['interface_hydrophobic_fraction']=float(np.mean((hyd[ip[:,0]]>1)&(hyd[ip[:,1]]>1))) if len(ip) else 0.
    out['interface_salt_fraction']=float(np.mean(charge[ip[:,0]]*charge[ip[:,1]]<-.5)) if len(ip) else 0.
    out['interface_charge_repulsion']=float(np.mean(charge[ip[:,0]]*charge[ip[:,1]]>.5)) if len(ip) else 0.
    ap,asample=limited_pairs(atoms,4.5,ag,ac)
    ad=np.linalg.norm(atoms[ap[:,0]]-atoms[ap[:,1]],axis=1);ai=ac[ap[:,0]]!=ac[ap[:,1]]
    for cutoff in (2,2.5,3,3.5,4,4.5):out[f'heavy_inter_{cutoff}']=float(np.sum(ai&(ad<cutoff))/n/max(asample**2,1e-4))
    out['heavy_intra_clash']=float(np.sum((~ai)&(np.abs(ag[ap[:,0]]-ag[ap[:,1]])>1)&(ad<2))/n/max(asample**2,1e-4))
    out['sampled_atoms']=float(asample<1)
    stats(out,'sequence_hydrophobicity',hyd)
    out['collapsed']=float(out['ca_inter_10']>15 or out['ca_degree_mean']>30 or np.median(rg/lengths**(1/3))<1.2)
    for name,k,v,maxkeys in (('inter',inter_keys,counts,30000),('intra',intra_keys,intra_counts,50000)):
        if len(k)>maxkeys:
            h=(k.astype(np.uint64)*np.uint64(104729))%np.uint64(1000003)
            selected=np.argsort(h,kind='stable')[:maxkeys];selected.sort();k=k[selected];v=v[selected]
        if name=='inter':inter_keys,counts=k,v
        else:intra_keys,intra_counts=k,v
    if not np.isfinite(list(out.values())).all():raise ValueError('nonfinite structure descriptor')
    return out,inter_keys,np.minimum(counts,255).astype(np.uint8),intra_keys,np.minimum(intra_counts,255).astype(np.uint8),ca.astype(np.float32),cb.astype(np.float32),types
