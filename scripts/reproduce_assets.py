"""Regenerate publication assets from the frozen result files, without datasets."""
from pathlib import Path
import argparse,hashlib,json
import asset_functions as a
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reproduce(out):
    ref=ROOT/'reference';t=json.loads((ref/'test_results.json').read_text());d=json.loads((ref/'development_results.json').read_text());b2=json.loads((ref/'additional_results.json').read_text());counts=json.loads((ref/'dataset_counts.json').read_text());register=json.loads((ref/'manuscript_numbers.json').read_text())
    for sub in ('tables','figures','build'):(out/sub).mkdir(parents=True,exist_ok=True)
    a.NUM.clear()
    for k,v in counts.items():a.rec(k,v)
    gt=dict(t['data']['goemotions']['test']);before=gt.pop('test_comments_after_filters');gt['test_comments_before_overlap_exclusion']=before;gt['test_comments_after_overlap_exclusion']=before-gt['excluded_for_text_or_thread_overlap_with_internal_pool'];a.rec('data.goe_test',gt)
    a.rec('data.red_test',t['data']['redocred']['test']);a.rec('data.e6',{k:{kk:vv for kk,vv in v.items() if kk in ('openml_data_id','n','d','q','split_sizes','never_cooccurring_pairs')} for k,v in t['data']['e6'].items()});a.rec('design.constants',{'B_primary':10000,'B_other':2000,'E4_R':1000,'dpll_cap':4096})
    for tr in a.NLP+a.E6:
        for e in a.EPS:
            for arm in a.MEM_ORDER:
                s=a.summ(t,tr,arm,e);a.rec(f'pereps.{tr}.{e}.{arm}',[s['coverage_cluster_weighted'],s['mean_log2_size']])
    a.table_data(t,out,counts['redocred_internal_counts'],counts['goe_split_sizes'])
    for fn in (a.table_primary,a.table_contrasts,a.table_secondary,a.table_chimera,a.table_e6):fn(t,out)
    a.table_dev(d,out)
    a.supp_full(t,out,a.PRIMARY,'supp_full_primary.tex','tab:s-full',r'Coverage / mean $\log_2|\Gamma|$ (bits) for every set at every level on the official test sets (primary block: calibration on the internal calibration and assessment splits). Membership-calibrated sets first, then the score-calibrated variants. The last column gives 95\% bootstrap intervals for coverage and size at $\varepsilon=0.10$.',a.NLP+a.E6)
    a.supp_full(t,out,'cal|test','supp_full_calonly.tex','tab:s-calonly',r'As Table~\ref{tab:s-full}, with calibration on the internal calibration split only.',a.NLP+a.E6)
    a.supp_full(t,out,'cal+assess|test_all','supp_full_testall.tex','tab:s-testall',r'As Table~\ref{tab:s-full} for GoEmotions with the 242 test comments that share text or a thread with the internal pool retained.',['GoE_q6','GoE_q28'])
    a.supp_contrasts_blocks(t,out);a.supp_e4(d,out);a.supp_selected(d,out);a.supp_e5(d,out);a.supp_chimera_cond(t,out)
    pins=json.loads((ref/'original_source_hashes.json').read_text());a.supp_provenance(t,out,{'script_sha256':pins['evaluation.py'],'validator_sha256':pins['validator.py'],'results_sha256':sha(ref/'test_results.json')})
    for fn in (a.fig_ratio_strip,a.fig_frontier,a.fig_coherence):fn(t,out)
    a.fig_coverage(t,d,out);a.derived(t,d)
    if b2['provenance']['test_results_sha256']!=sha(ref/'test_results.json'):raise ValueError('additional analysis provenance mismatch')
    a.b2_register(b2,t);a.b2_derived(b2,t);a.table_tree(b2,out);a.table_annotation(b2,t,out);a.table_timing(b2,out);a.supp_tree_all(b2,out);a.supp_tree_coherence(b2,out);a.supp_e12_all(b2,t,out);a.supp_e12_sizes(b2,t,out);a.supp_b2_provenance(b2,out,{'b2_results_sha256':sha(ref/'additional_results.json')})
    (out/'build/numbers.json').write_text(json.dumps(a.NUM,indent=1,default=float))
    expected_extra={'data.goe_training_file_comments','data.red_training_file_documents','descriptive.clause_structure','descriptive.goe_q6_example','descriptive.coverage_by_retained_raters','descriptive.re_docred_candidate_types'}
    if set(register)-set(a.NUM)!=expected_extra or any(register.get(k)!=v for k,v in a.NUM.items()):raise ValueError('manuscript register mismatch')
    tables=json.loads((ref/'figure_source_inventory.json').read_text())['generated_tables']
    if set(tables)!={p.name for p in (out/'tables').glob('*.tex')}:raise ValueError('table inventory mismatch')
    for name, expected in tables.items():
        if sha(out/'tables'/name)!=expected:raise ValueError('table mismatch: '+name)
    print(f'PASS: {len(a.NUM)} generated register entries, {len(tables)} byte-identical table fingerprints and four quantitative plots')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'outputs/manuscript');reproduce(p.parse_args().out)
