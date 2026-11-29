"""Check manuscript descriptive quantities supported by numerical records and group maps."""
import argparse
import json
import numpy as np
from replay_checkpoints import close,ROOT

def verify():
 r=json.loads((ROOT/'reference/manuscript_numbers.json').read_text());t=json.loads((ROOT/'reference/test_results.json').read_text());n=0
 for tr,arms in r['descriptive.clause_structure'].items():
  for arm,vals in arms.items():
   s=t['tracks'][tr]['cal+assess|test']['eps_0.10']['summary'][arm+'|mem']
   for k,v in vals.items():close(s[k],v,tr+'/'+arm+'/'+k);n+=1
 for tr,groups in r['descriptive.coverage_by_retained_raters'].items():
  with np.load(ROOT/'data/grouping'/f'{tr}__test.npz',allow_pickle=False) as z:uc=z['unit_cluster']
  counts=np.bincount(uc)
  with np.load(ROOT/'data/confirmatory'/f'{tr}__cal+assess__test.npz',allow_pickle=False) as a:cov=np.bincount(uc,weights=a['RD_WR|mem@0.10::unit_cov'])/counts
  for k,mask in [('1–2',counts<=2),('3',counts==3),('≥4',counts>=4)]:
   close(mask.sum(),groups[k]['comments'],tr+'/'+k);close(cov[mask].mean(),groups[k]['coverage'],tr+'/'+k);n+=2
 for tr,s in r['descriptive.re_docred_candidate_types'].items():
  with np.load(ROOT/'data/grouping'/f'{tr}__candidate_types.npz',allow_pickle=False) as z:typ=z['candidate_type'];obs=z['swap_union_observed']
  with np.load(ROOT/'data/confirmatory'/f'{tr}__cal+assess__test.npz',allow_pickle=False) as a:
   arms=['BOX_M0','2CNF_M0','BOX_WR','RD_WR','RD_PERM','CDIOC'];common=np.logical_and.reduce([a[x+'|mem@0.10::cand_a']&a[x+'|mem@0.10::cand_b'] for x in arms]);rej=~a['RD_WR|mem@0.10::cand_u']
  close(obs.sum(),s['swaps_with_observed_union'],tr);close((common&obs).sum(),s['matched_swaps_with_observed_union'],tr);n+=2
  for k,key in [(0,'swap'),(1,'cross')]:close((common&(typ==k)).sum(),s[key]['n'],tr);close((common&(typ==k)&rej).sum(),s[key]['excluded'],tr);n+=2
 # The public example gives label names, but the checkpoint contains only membership and size evidence.
 x=r['descriptive.goe_q6_example'];i=x['test_region_zero_based'];k=x['candidate_zero_based']
 with np.load(ROOT/'data/grouping/GoE_q6__test.npz',allow_pickle=False) as z:close(np.bincount(z['unit_cluster'])[i],x['n_raters'],'example rater count');close(z['candidate_cluster'][k],i,'example region');n+=2
 with np.load(ROOT/'data/confirmatory/GoE_q6__cal+assess__test.npz',allow_pickle=False) as a:
  for arm,key in [('RD_WR','quadratic_size'),('BOX_M0','marginal_interval_size'),('BOX_WR','interval_projection_size')]:
   pre=arm+'|mem@0.10::';close(2**a[pre+'vol'][i],x[key],arm);close(a[pre+'cand_a'][k],1,arm);close(a[pre+'cand_b'][k],1,arm);close(a[pre+'cand_u'][k],arm!='RD_WR',arm);n+=4
  close(a['RD_WR|mem@0.10::gap'][i],2,'example free coordinates');close(a['RD_WR|mem@0.10::clauses'][i],1,'example clause count');n+=2
 print(f'PASS: {n} descriptive scalar checks (source-text identities and raw label names not released)')
if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    verify()
