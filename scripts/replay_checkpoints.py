"""Independently check archived Phase B results from numerical checkpoints."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def close(observed, expected, name):
    if not math.isclose(float(observed), float(expected), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f'{name}: {observed!r} != {expected!r}')

def holm(p):
    ordered = sorted(p, key=p.get)
    adjusted = {}
    running = 0.0
    for i, k in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered)-i)*p[k]))
        adjusted[k] = running
    return adjusted

def replay(root=ROOT):
    reference = json.loads((root/'reference/confirmatory.json').read_text())
    counts = dict(checkpoints=0, cells=0, scalar_checks=0, size_cells=0, cluster_coverage_cells=0, chimera_cells=0, contrast_cells=0, holm_comparisons=0)
    def check(a,b,name):
        close(a,b,name)
        counts['scalar_checks'] += 1
    for track, blocks in reference['tracks'].items():
        for block, epsilons in blocks.items():
            path = root/'data/confirmatory'/f'{track}__{block.replace("|", "__")}.npz'
            with np.load(path, allow_pickle=False) as archive:
                expected = set()
                counts['checkpoints'] += 1
                for eps, result in epsilons.items():
                    evs = {}
                    for arm, s in result['summary'].items():
                        prefix = f'{arm}@{eps.removeprefix("eps_")}::'
                        fields = ('vol','exact','empty','gap','clauses','region','unit_idx','unit_cov','cand_idx','cand_a','cand_b','cand_u','nc_elig','nc_cert','t_struct','t_count')
                        expected.update(prefix+f for f in fields)
                        v = {f:archive[prefix+f] for f in fields}
                        evs[arm]=v
                        counts['cells']+=1
                        tag=f'{track}/{block}/{eps}/{arm}'
                        for f in ('region','unit_idx','cand_idx'):
                            if not np.array_equal(v[f],np.arange(len(v[f]))):
                                raise ValueError(f'{tag}/{f}: unexpected index ordering')
                        check(len(v['region']), s['n_regions'],tag+'/regions')
                        check(len(v['unit_idx']), s['n_units'],tag+'/units')
                        check(v['unit_cov'].mean(),s['coverage_unit_weighted'],tag+'/unit coverage')
                        check(1-v['exact'].mean(),s['share_regions_size_upper_bound'],tag+'/upper bound share')
                        check(v['empty'].mean(),s['share_regions_empty'],tag+'/empty share')
                        check(v['t_struct'].item(),s['seconds_struct'],tag+'/recorded structure time')
                        check(v['t_count'].item(),s['seconds_count'],tag+'/recorded count time')
                        if s['n_clusters']==s['n_regions']:
                            check(v['vol'].mean(),s['mean_log2_size'],tag+'/mean size')
                            counts['size_cells']+=1
                        if s['n_clusters']==s['n_units']:
                            check(v['unit_cov'].mean(),s['coverage_cluster_weighted'],tag+'/cluster coverage')
                            counts['cluster_coverage_cells']+=1
                        if 'never_cooccurring_pairs' in s:
                            n=s['never_cooccurring_pairs']; el=v['nc_elig']; ce=v['nc_cert']
                            check(el.sum(),n['eligible'],tag+'/NC eligible'); check(ce.sum(),n['certified'],tag+'/NC certified'); check((el>0).sum(),n['regions_with_eligible'],tag+'/NC regions')
                            if el.sum(): check(ce.sum()/el.sum(),n['rate'],tag+'/NC rate')
                    both={k:v['cand_a'] & v['cand_b'] for k,v in evs.items() if len(v['cand_idx'])}
                    if both:
                        family=[k for k in both if k.endswith('|mem') and not k.startswith('LP_RESTRICTED')]
                        common=np.logical_and.reduce([both[k] for k in family])
                        for k, b in both.items():
                            rejected=b & ~evs[k]['cand_u']; s=result['summary'][k]
                            for field, den, num in [('chimera_conditional',b,rejected),('chimera_common_denominator',common,rejected & common)]:
                                z=s[field]; tag=f'{track}/{block}/{eps}/{k}/{field}'
                                check(den.sum(),z['denominator'],tag+'/denominator'); check(num.sum(),z['numerator'],tag+'/numerator')
                                if den.sum(): check(num.sum()/den.sum(),z['rate'],tag+'/rate')
                            counts['chimera_cells']+=1
                    for contrast,c in result['contrasts'].items():
                        a,b=contrast.split(' - ')
                        if result['summary'][a]['n_clusters']==result['summary'][a]['n_regions']:
                            delta=(evs[a]['vol']-evs[b]['vol']).mean()
                            check(delta,c['mean'],contrast+'/paired mean'); check(2**delta,c['geometric_mean_size_ratio'],contrast+'/size ratio')
                            counts['contrast_cells']+=1
                if expected!=set(archive.files): raise ValueError(f'{path.name}: checkpoint field inventory mismatch')
    family=reference['primary_family_holm']
    for k, value in holm(family['pvalues_bootstrap']).items():
        check(value,family['holm_adjusted'][k],k+'/Holm'); counts['holm_comparisons']+=1
    b2=json.loads((root/'reference/phase_b2.json').read_text())
    extra=0
    for name in ('E12b_holm','E13_holm'):
        family=b2[name]
        for k,value in holm(family['pvalues_bootstrap']).items():
            close(value,family['holm_adjusted'][k],name+'/'+k); extra+=1
    counts['additional_holm_comparisons']=extra
    return counts

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--out',type=Path); a=p.parse_args()
    result=replay(a.root); print(json.dumps(result,indent=2))
    if a.out: a.out.write_text(json.dumps(result,indent=2)+'\n')
