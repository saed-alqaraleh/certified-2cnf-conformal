"""Recompute the confirmatory estimands, bootstrap intervals, and primary Holm family.

Group indices preserve the original sorted resampling order. All numerical
outcomes come from the archived checkpoints, not from the reference summaries.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from replay_checkpoints import close, holm, ROOT

SEED=20261121

def replay(root=ROOT):
    ref=json.loads((root/'reference/confirmatory.json').read_text())
    checks=0; cells=0; contrasts=0; primary={}
    def ck(a,b,tag):
        nonlocal checks
        close(a,b,tag);checks+=1
    def ci(a,b,tag):
        if b is None:
            if not np.isnan(a).all(): raise ValueError(tag)
            return
        for x,y in zip(np.nanpercentile(a,[2.5,97.5]),b):ck(x,y,tag)
    for tr,blocks in ref['tracks'].items():
        for split in sorted({k.split('|')[1] for k in blocks}):
            if tr.startswith('E6'):
                n=blocks[f'cal+assess|{split}']['eps_0.10']['summary']['RD_WR|mem']['n_clusters']
                uc=rc=g=np.arange(n);cc=np.empty(0,int)
            else:
                with np.load(root/'data/grouping'/f'{tr}__{split}.npz',allow_pickle=False) as z:
                    uc,rc,g,cc=(z[k] for k in ('unit_cluster','region_cluster','cluster_group','candidate_cluster'))
            C=len(g); _,inv=np.unique(g,return_inverse=True); G=int(inv.max())+1
            gn=np.bincount(inv,minlength=G).astype(float)
            nu=np.bincount(uc,minlength=C); nr=np.bincount(rc,minlength=C)
            if np.any(nu==0) or np.any(nr==0):raise ValueError('empty cluster')
            # Identical generator, seed and shape to the frozen run; transform draws into counts.
            rng=np.random.default_rng(SEED)
            W=np.empty((10000,G),dtype=np.float64)
            for lo in range(0,10000,500):
                draw=rng.integers(0,G,size=(500,G))
                for j,row in enumerate(draw): W[lo+j]=np.bincount(row,minlength=G)
            dn=W@gn
            def agg(x,ids,den):return np.bincount(ids,weights=x,minlength=C)/den
            def grouped(x):return np.bincount(inv,weights=x,minlength=G)
            for block,es in blocks.items():
                if block.split('|')[1]!=split:continue
                with np.load(root/'data/confirmatory'/f'{tr}__{block.replace("|","__")}.npz',allow_pickle=False) as a:
                    for ek,r in es.items():
                        e=ek.removeprefix('eps_');B=10000 if block=='cal+assess|test' and e=='0.10' else 2000
                        summary=r['summary'];cl={}; flags={}; specs=[];columns=[]
                        def add(v):
                            columns.append(grouped(v)); return len(columns)-1
                        for arm,s in summary.items():
                            prefix=f'{arm}@{e}::';get=lambda name:a[prefix+name]
                            if len(get('unit_cov'))!=len(uc) or len(get('vol'))!=len(rc):raise ValueError('group dimensions')
                            cov=agg(get('unit_cov').astype(float),uc,nu);vol=agg(get('vol'),rc,nr)
                            gap=agg(np.nan_to_num(get('gap').astype(float)),rc,nr);cls=agg(np.nan_to_num(get('clauses').astype(float)),rc,nr)
                            for key,value in [('coverage_cluster_weighted',cov.mean()),('mean_log2_size',vol.mean()),('mean_gap',gap.mean()),('mean_gap_2clauses',cls.mean())]:ck(value,s[key],f'{tr}/{block}/{e}/{arm}/{key}')
                            cl[arm]=(cov,vol);specs.append(('mean',add(cov),s['coverage_ci95']));specs.append(('mean',add(vol),s['log2_size_ci95']));cells+=1
                            if len(get('cand_idx')):
                                if len(get('cand_idx'))!=len(cc):raise ValueError('candidate grouping dimensions')
                                flags[arm]=(get('cand_a')&get('cand_b'),get('cand_u'))
                        if flags:
                            common=np.logical_and.reduce([x[0] for k,x in flags.items() if k.endswith('|mem') and not k.startswith('LP_RESTRICTED')])
                            for arm,(both,union) in flags.items():
                                rej=both & ~union
                                for field,den,num in [('chimera_conditional',both,rej),('chimera_common_denominator',common,rej&common)]:
                                    s=summary[arm][field];dc=np.bincount(cc,weights=den,minlength=C);nc=np.bincount(cc,weights=num,minlength=C)
                                    specs.append(('ratio',add(nc),add(dc),s['ci95']))
                        for name,s in r['contrasts'].items():
                            a1,a2=name.split(' - ');v=cl[a1][1]-cl[a2][1];cov=cl[a1][0].mean()-cl[a2][0].mean()
                            ck(v.mean(),s['mean'],name);ck(2**v.mean(),s['geometric_mean_size_ratio'],name);ck(cov,s['coverage_difference'],name)
                            specs.append(('contrast',add(v),s,name));contrasts+=1
                        # Shared draws; float64 count-weighted sums reproduce the exact estimands.
                        out=W[:B]@np.stack(columns,axis=1)
                        for spec in specs:
                            kind,j,*args=spec
                            if kind=='mean':ci(out[:,j]/dn[:B],args[0],f'{tr}/{block}/{e}/CI')
                            elif kind=='ratio':
                                k,expected=args;den=out[:,k]; vals=np.divide(out[:,j],den,out=np.full(B,np.nan),where=den>0)
                                ci(vals,expected,f'{tr}/{block}/{e}/ratio CI')
                            else:
                                s,name=args;vals=out[:,j]/dn[:B];ci(vals,s['ci95'],name)
                                p=min(1.,2*min(((vals<=0).sum()+1)/(B+1),((vals>=0).sum()+1)/(B+1)))
                                ck(p,s['p_boot'],name+'/p')
                                key=f'{tr}: {name}'
                                if block=='cal+assess|test' and e=='0.10' and key in ref['primary_family_holm']['pvalues_bootstrap']:primary[key]=p
                print(f'PASS {tr}/{block}',flush=True)
            del W
    expected=ref['primary_family_holm'];
    if primary.keys()!=expected['pvalues_bootstrap'].keys():raise ValueError('primary family mismatch')
    for k,v in primary.items():ck(v,expected['pvalues_bootstrap'][k],k)
    for k,v in holm(primary).items():ck(v,expected['holm_adjusted'][k],k+'/Holm')
    return {'cells':cells,'paired_contrasts':contrasts,'scalar_checks':checks,'primary_pvalues':len(primary)}
if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(replay(),indent=2))
