"""Prepare local language feature bundles from pinned datasets and encoder revision."""
import argparse
import json
import shutil
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import language_data as ld, evaluation as ev

FIELDS = ('X','region_cluster','unit_vec','unit_region','cluster_group','cand_region','cand_a','cand_b')
FILES = {'goemotions': ('train.tsv','test.tsv','goemotions_1.csv','goemotions_2.csv','goemotions_3.csv'), 'redocred': ('train_revised.json','dev_revised.json','test_revised.json')}


def require_hash(path, name, pins):
    if ld.sha_file(path) != pins[name]:
        raise ValueError(f'Frozen source hash mismatch: {name}')


def save_track(output, track, bundles):
    target = output / track
    target.mkdir(parents=True, exist_ok=True)
    bundles['cal+assess'] = ev.concat_bundles([bundles['cal'],bundles['assess']],track+':cal+assess')
    for part,b in bundles.items():
        arrays = {k:getattr(b,k) for k in FIELDS}
        if arrays['cand_region'] is None:
            arrays.update(cand_region=np.empty(0,int),cand_a=np.empty((0,b.q),np.int8),cand_b=np.empty((0,b.q),np.int8))
        np.savez_compressed(target/(part+'.npz'),**arrays)


def prepare_goe(cfg,rev,source,out,pins,verify_only):
    work=out/'workspace_goemotions'; cfg=dict(cfg,CPU_BUDGET_MINUTES=10**6)
    ctx=ld.Context(cfg,work); raw=ctx.cache/'raw';raw.mkdir(parents=True,exist_ok=True)
    for n in FILES['goemotions']:
        shutil.copyfile(source/n,raw/n)
    comments=ld.load_source(ctx); splits,gmap,_=ld.choose_splits(ctx,comments)
    require_hash(ctx.output/'splits.json','splits.json',pins)
    require_hash(ctx.output/'labels.json','labels.json',pins)
    labels=ld.read_json(ctx.output/'labels.json')
    if verify_only:
        print('PASS: GoEmotions raw inputs, split and label hashes');return
    ld.write_json(ctx.output/'environment_and_revision.json',{'model_id':cfg['ENCODER_MODEL'],'resolved_sha':rev})
    emb,fp=ld.embedding_cache(ctx,comments,splits)
    ref=json.loads((ROOT/'reference/test_results.json').read_text())
    if fp != ref['data']['goemotions']['embedding_fingerprint']:
        raise ValueError('Encoder input fingerprint mismatch')
    tests,_=ld.goemotions_test({'GOE_TEST_URL':ld.TRAIN_URL.replace('train.tsv','test.tsv')},ctx,comments,splits,labels,cfg)
    for tr,lab in [('GoE_q6',labels['top6_labels']),('GoE_q28',labels['all28_labels'])]:
        dat=ld.build_split_arrays(comments,splits,lab,perm_seed=cfg['SPLIT_SEED'])
        bundles={s:ev._goe_bundle(f'{tr}:{s}',emb[s],dat[s]['ids'],dat[s]['ratings_list'],[gmap[r] for r in dat[s]['ids']]) for s in splits}
        bundles.update(test=tests[tr]['primary'],test_all=tests[tr]['all']);save_track(out,tr,bundles)


def prepare_red(cfg,rev,source,out,pins,verify_only):
    work=out/'workspace_redocred';(work/'output').mkdir(parents=True,exist_ok=True)
    train,dev,test=[json.loads((source/n).read_text()) for n in FILES['redocred']]
    df={ld.doc_text_fingerprint(d) for d in dev};docs=[d for d in train if ld.doc_text_fingerprint(d) not in df]
    if len(docs)!=3052 or sum(len(d['labels']) for d in docs)!=85881:
        raise ValueError('Re-DocRED duplicate firewall mismatch')
    splits,top3,top14=ld.choose_doc_splits(work,docs,cfg['DOC_SPLITS'],cfg['SPLIT_SEED'])
    require_hash(work/'output/doc_splits.json','doc_splits.json',pins)
    fps={ld.doc_text_fingerprint(d) for d in docs}|df
    kept=[d for d in test if ld.doc_text_fingerprint(d) not in fps]
    elig=[i for i,d in enumerate(kept) if len({tuple(sorted((int(l['h']),int(l['t'])))) for l in d['labels'] if int(l['h'])!=int(l['t'])})>=2]
    ref=json.loads((ROOT/'reference/test_results.json').read_text())['data']['redocred']
    if (len(test),len(test)-len(kept),len(elig)) != tuple(ref['test'][k] for k in ('test_docs','removed_by_duplicate_firewall','eligible_docs')) or ref['relations']!={'ReD_q6':top3,'ReD_q28':top14}:
        raise ValueError('Re-DocRED test eligibility or relation vocabulary mismatch')
    if verify_only:
        print('PASS: Re-DocRED raw inputs, split hash, vocabulary and test eligibility');return
    emb=ld.encode_redocred_docs(cfg,docs,sorted(set(sum(splits.values(),[]))),rev)
    temb=ld.encode_redocred_docs(cfg,kept,elig,rev)
    for tr,rel in [('ReD_q6',top3),('ReD_q28',top14)]:
        data=ld.build_bidirectional_pair_dataset(docs,splits,emb,rel,perm_seed=cfg['SPLIT_SEED'])
        td=ld.build_bidirectional_pair_dataset(kept,{'test':elig},temb,rel,perm_seed=cfg['SPLIT_SEED'])
        bundles={s:ev._red_bundle(f'{tr}:{s}',d) for s,d in data.items()};bundles['test']=ev._red_bundle(f'{tr}:test',td['test']);save_track(out,tr,bundles)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',choices=FILES);p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--verify-inputs',action='store_true',help='Check raw data and partition construction without loading an encoder');a=p.parse_args()
    out=a.output.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'local_data'):
        p.error('Within the repository, output must be under the ignored local_data directory')
    pins=json.loads((ROOT/'reference/grouping_source_hashes.json').read_text());config=json.loads((ROOT/'configs/language_features.json').read_text())[a.dataset]
    for n in FILES[a.dataset]:require_hash(a.source/n,n,pins)
    (prepare_goe if a.dataset=='goemotions' else prepare_red)(config['config'],config['encoder_revision'],a.source,a.output,pins,a.verify_inputs)
    if not a.verify_inputs: print('Local bundles prepared; run frozen-model replay to check numerical equivalence.')


if __name__=='__main__':main()
