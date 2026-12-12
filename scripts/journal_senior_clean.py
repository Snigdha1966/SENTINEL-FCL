"""Input-provenance correction, not performance retuning.

Keep completed unaffected Avenue cohorts with explicit file hashes. Exclude the
confirmed byte-duplicate ShanghaiTech test clip122 before ANY adaptation/probing.
All ShanghaiTech cases are rerun, no partial-seed survivor pooling. Original
sources, failed attempts, protected releases and historical results stay intact.
"""
from __future__ import annotations
import argparse
import inspect
from pathlib import Path
import shutil

import torch

from scripts import journal_senior_extension as E
from scripts import journal_senior_contamination as C
from scripts import journal_senior_analysis as A
from sentinel.critical_revision import pipeline as P
from sentinel.utils import get_device,set_seed

OLD=E.ROOT
CLEAN=Path('results/eval/journal_senior_clean_20261021')
sha,read,write=E.sha,E.read,E.write


def filter_streams(dataset,data,streams):
    if dataset!='shanghaitech':return streams
    kept=[]
    for xs in streams:kept.append([(v,q,r) for v,q,r in xs if int(data['test_video'][r[0]])!=122])
    assert sum(map(len,streams))-sum(map(len,kept))==2,'Expected exactly the confirmed256-frame duplicated clip'
    return kept


def effective_partition(dataset):
    p=read(E.PRIMARY/(dataset+'_partition.json'))
    if dataset=='shanghaitech':p['selected_test_video_ids']=[v for v in p['selected_test_video_ids'] if v!=122]
    p['source_partition_sha256']=sha(E.PRIMARY/(dataset+'_partition.json'))
    p['excluded_duplicate_test_video_ids']=[122] if dataset=='shanghaitech' else []
    p['scope']='same original record IDs/projection/releases; exclusion before stream/probe construction, no resanitization'
    return p


def copy_cohorts(source,destination,methods):
    completed=[];hashes={}
    for seed in range(15):
        for eps in [2.,8.,0.]:
            name=f'avenue_s{seed}_eps{eps:g}';src=source/name;dest=destination/name
            for method in methods:
                r=read(src/(method+'.json'))
                assert r['dataset']=='avenue' and r['seed']==seed and r['epsilon_setting']==eps
                completed.append(['avenue',seed,eps,method])
            for p in src.iterdir():
                if p.is_file():hashes[str(p.relative_to(source))]=sha(p)
            shutil.copytree(src,dest)
            for p in dest.iterdir():
                if p.is_file():assert sha(p)==hashes[str(p.relative_to(destination))]
    return {'completed':completed,'files':hashes,'scope':'complete unaffected Avenue cohort reused, not an independent rerun'}


def register():
    get_device();assert not CLEAN.exists();proof=read(OLD/'DUPLICATE_SOURCE_CHECK.json')
    assert proof['byte_identical_source_jpeg_sequences'] and proof['matching_frame_byte_positions']==256
    assert proof['test']['annotated_anomaly_frames']==0
    p=read(OLD/'protocol.json')
    for name,h in p['source_sha256'].items():assert sha(name)==h,name
    status=read(OLD/'primary/status.json')
    avenue_expected={('avenue',s,e,m) for s in range(15) for e in p['epsilons'] for m in p['methods']}
    assert avenue_expected.issubset(set(map(tuple,status['completed']))) and len(avenue_expected)==810
    CLEAN.mkdir();(CLEAN/'primary').mkdir()
    reused=copy_cohorts(OLD/'primary',CLEAN/'primary',p['methods']);write(CLEAN/'reused_main_manifest.json',reused)
    shutil.copytree(OLD/'used_sources',CLEAN/'used_sources')
    rel=Path(__file__).resolve().relative_to(Path.cwd());p['source_sha256'][str(rel)]=sha(rel)
    dest=CLEAN/'used_sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(rel,dest)
    p['input_correction']={'reason':'confirmed byte-identical full source footage across training/test',
        'exclude_test_clip':122,'exclude_test_directory':'06_011','keep_normal_train_clip':141,'train_directory':'06_010',
        'frames':256,'source_proof_sha256':sha(OLD/'DUPLICATE_SOURCE_CHECK.json'),
        'new_sanitizations':0,'original_cache_release_accounting_unchanged':True,
        'reused_complete_avenue_identities':810,'rerun_all_shanghaitech_identities':810,
        'changes_to_model_hyperparameters_or_inference_families':False,
        'old_shanghaitech_results':'historical diagnostics only; not pooled with clean validation'}
    write(CLEAN/'protocol.json',p);shutil.copyfile(OLD/'INFERENCE_SPECIFICATION.json',CLEAN/'INFERENCE_SPECIFICATION.json')
    for name in ['DUPLICATE_SOURCE_CHECK.json','INPUT_PROVENANCE_AUDIT.json']:
        shutil.copyfile(OLD/name,CLEAN/name)
    shutil.copytree(OLD/'egress_audit',CLEAN/'egress_audit')
    for dataset in p['datasets']:write(CLEAN/'primary'/(dataset+'_partition.json'),effective_partition(dataset))
    cp=read(OLD/'contamination_counterfactual/protocol.json')
    for name,h in cp['source_sha256'].items():assert sha(name)==h,name
    (CLEAN/'contamination_counterfactual/runs').mkdir(parents=True)
    reused=copy_cohorts(OLD/'contamination_counterfactual/runs',CLEAN/'contamination_counterfactual/runs',cp['policies'])
    assert len(reused['completed'])==90;write(CLEAN/'reused_counter_manifest.json',reused)
    cp['source_sha256'][str(rel)]=sha(rel);cp['shared_reference']=str(CLEAN/'primary');cp['input_correction']=p['input_correction']
    write(CLEAN/'contamination_counterfactual/protocol.json',cp)
    shutil.copytree(OLD/'contamination_counterfactual/used_sources',CLEAN/'contamination_counterfactual/used_sources')
    dest=CLEAN/'contamination_counterfactual/used_sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(rel,dest)
    write(OLD/'PROVENANCE_CORRECTION_NOTICE.json',{'new_clean_root':str(CLEAN),'excluded_duplicate_test_clip':122,
        'old_shanghaitech_not_final_inference':True,'complete_avenue_reused_only_with_hash_receipts':True})
    print('Registered clean1620 cohort:810 complete Avenue cases reused,810 ShanghaiTech reruns; counter90+90.')


def pilot():
    get_device();folder=CLEAN/'clean_pilot';folder.mkdir(exist_ok=False);args=E.bargs(False);dev=get_device()
    data=E.B.load_data(Path('data/cache/shanghaitech/resnet18'),args,dev)
    cohort=folder/'shanghaitech_s0_eps8';boot,cal,streams,_,_,_=E.B.prepare(data,args,8.,0,cohort)
    filtered=filter_streams('shanghaitech',data,streams)
    new,probes,thresholds,ends,audit=E.S.probes_and_streams(data,filtered)
    excluded=set(torch.nonzero(data['test_video']==122,as_tuple=True)[0].tolist())
    assert not excluded.intersection(audit['adapt_test_ids']) and not excluded.intersection(audit['mixed_probe_test_ids'])
    for name in ['shared_async','sync_gated']:
        cfg,cls=E.S.config_for(name,read(CLEAN/'protocol.json')['period']);set_seed(0)
        plain=P.run_loop(boot,cal,new,cfg,0)
        observer=E.S.RetentionObserver(probes,thresholds,ends);set_seed(0)
        observed=E.S.instrumented_loop(boot,cal,new,cfg,0,observer,cls);E.S.assert_parity(plain,observed)
    write(folder/'verification.json',{'state':'passed','excluded_all256_duplicate_rows':True,
        'observer_matches_original_on_clean_inputs_sync_and_async':True,'new_sanitizations':0,
        'source_sha256':sha(__file__),'normal_train_clip_retained':141})
    print('Clean-input exclusion and sync/async observer parity passed.')


def main_run():
    assert read(CLEAN/'clean_pilot/verification.json')['state']=='passed'
    src=inspect.getsource(E.run)
    old="folder=root/'primary';folder.mkdir(exist_ok=False);completed=[]"
    assert src.count(old)==1
    src=src.replace(old,"folder=root/'primary';folder.mkdir(exist_ok=True);completed=read(root/'reused_main_manifest.json')['completed']")
    assert src.count("for dataset in p['datasets']:")==1
    src=src.replace("for dataset in p['datasets']:","for dataset in ['shanghaitech']:")
    marker='                    new,probes,thresholds,ends,audit=S.probes_and_streams(data,streams)'
    assert src.count(marker)==1
    src=src.replace(marker,"                    streams=filter_streams(dataset,data,streams)\n"+marker)
    marker="            shutil.copyfile(PRIMARY/(dataset+'_partition.json'),folder/(dataset+'_partition.json'))"
    assert src.count(marker)==1
    src=src.replace(marker,"            write(folder/(dataset+'_partition.json'),effective_partition(dataset))")
    ns=dict(vars(E));ns.update(filter_streams=filter_streams,effective_partition=effective_partition)
    exec(compile(src,'<clean-filtered-main>','exec'),ns);ns['run'](CLEAN)


def counter_run():
    assert read(CLEAN/'clean_pilot/verification.json')['state']=='passed'
    src=inspect.getsource(C.run)
    marker="out=STUDY/'runs';out.mkdir(exist_ok=False);done=[];args=bargs(False)"
    assert src.count(marker)==1
    src=src.replace(marker,"out=STUDY/'runs';out.mkdir(exist_ok=True);done=read(ROOT/'reused_counter_manifest.json')['completed'];args=bargs(False)")
    assert src.count("for dataset in p['datasets']:")==1
    src=src.replace("for dataset in p['datasets']:","for dataset in ['shanghaitech']:")
    marker='                    new,probes,thresholds,ends,audit=S.probes_and_streams(data,streams)'
    assert src.count(marker)==1
    src=src.replace(marker,"                    streams=filter_streams(dataset,data,streams)\n"+marker)
    ns=dict(vars(C));ns.update(ROOT=CLEAN,STUDY=CLEAN/'contamination_counterfactual',filter_streams=filter_streams)
    exec(compile(src,'<clean-filtered-counterfactual>','exec'),ns);ns['run']()


def analyze():
    if not (CLEAN/'final_analysis/analysis_summary.json').exists():A.final(CLEAN)
    else:assert read(CLEAN/'final_analysis/analysis_summary.json')['verified_identities']==1620
    ns=dict(vars(C));ns.update(ROOT=CLEAN,STUDY=CLEAN/'contamination_counterfactual')
    exec(compile(inspect.getsource(C.analyze),'<clean-counter-analysis>','exec'),ns);ns['analyze']()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['register','pilot','main_run','counter_run','analyze']);args=ap.parse_args()
    get_device();globals()[args.action]()
