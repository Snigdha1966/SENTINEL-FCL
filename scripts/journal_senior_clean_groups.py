"""Fixed G=1/3/4 sensitivity correction after the source-duplicate audit.

The G=2 primary reference remains fixed. This is assessment-driven known-data
sensitivity, not new camera evidence or a test-based choice of group count.
"""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import shutil
import time
import traceback

import numpy as np
import torch

from scripts import journal_senior_extension as E
from scripts import journal_senior_clean as C
from scripts import journal_senior_analysis as A
from scripts.journal_integrated_analysis import estimate, contrast, holm
from sentinel.utils import get_device, set_seed

STUDY=C.CLEAN/'group_sensitivity'
GROUPS=[1,3,4]
ENDPOINTS=['prequential_auc','normal_fpr_increase','anchored_normal_forgetting']


def check_sources(p):
    for name,h in p['source_sha256'].items(): assert E.sha(name)==h,name


def register():
    get_device();assert not STUDY.exists()
    parent=E.read(C.CLEAN/'protocol.json');check_sources(parent)
    sources=dict(parent['source_sha256'])
    sources['scripts/journal_senior_analysis.py']=E.sha('scripts/journal_senior_analysis.py')
    sources['scripts/journal_senior_relocated.py']=E.sha('scripts/journal_senior_relocated.py')
    sources['scripts/journal_senior_clean_groups.py']=E.sha(__file__)
    spec=[{'dataset':d,'epsilon_setting':e,'group_count':g,'endpoint':k}
          for d in parent['datasets'] for e in parent['epsilons'] for g in GROUPS for k in ENDPOINTS]
    assert len(spec)==54
    p={'registered_date':'2026-10-21','purpose':'replace affected historical G sensitivity with exact clean-stream counterparts',
       'datasets':parent['datasets'],'seeds':parent['seeds'],'epsilons':parent['epsilons'],'groups':GROUPS,
       'expected_identities':270,'fixed_primary_group_count':2,'reference':str(C.CLEAN/'primary'),
       'period':parent['period'],'input_correction':parent['input_correction'],'source_sha256':sources,
       'new_sanitizations':0,'same_public_block_ids_noise_cache_probes_order_and_delays':True,
       'only_configuration_change':'group_count1/3/4 in shared_async; all other fields unchanged',
       'comparisons':spec,'family_size':54,
       'correction':'separate global54 family, paired two-sided t and Wilcoxon; original306/48 families unchanged',
       'undefined':'any undefined15-seed endpoint retains an untested family slot; never infer from survivors',
       'limits':['assessment-driven known benchmarks, not new independent cameras',
                 'all group settings reported, no test-driven choice of G',
                 'routing/group count changes downstream admission, updates and state jointly',
                 'common memory ceilings do not imply equal actual memory or payload']}
    STUDY.mkdir();E.write(STUDY/'protocol.json',p)
    for name in sources:
        dest=STUDY/'used_sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,dest)
    print('Registered270 clean G sensitivity identities and separate54 comparisons.')


def prepare(dataset,seed,eps,folder,device):
    args=E.bargs(False)
    data=E.B.load_data(Path('data/cache')/dataset/'resnet18',args,device)
    boot,cal,streams,ledger,_,_=E.B.prepare(data,args,eps if eps>0 else None,seed,folder)
    streams=C.filter_streams(dataset,data,streams)
    new,probes,thresholds,ends,audit=E.S.probes_and_streams(data,streams)
    return data,boot,cal,new,ledger,probes,thresholds,ends,audit


def pilot():
    device=get_device();p=E.read(STUDY/'protocol.json');check_sources(p)
    out=STUDY/'pilot';out.mkdir(exist_ok=False);matched=[];finite=[]
    for dataset in p['datasets']:
        cohort=out/(dataset+'_s0_eps8')
        data,boot,cal,streams,ledger,probes,thresholds,ends,audit=prepare(dataset,0,8.,cohort,device)
        cfg,cls=E.S.config_for('shared_async',p['period'])
        for g in [2]+GROUPS:
            observer=E.S.RetentionObserver(probes,thresholds,ends)
            config=replace(cfg,group_count=g);assert config.groups==g
            assert {k:v for k,v in asdict(config).items() if k!='group_count'}=={k:v for k,v in asdict(cfg).items() if k!='group_count'}
            set_seed(0);loop=E.S.instrumented_loop(boot,cal,streams,config,0,observer,cls)
            assert all(torch.isfinite(x['scores']).all() for x in loop['local_query_outputs'])
            if g==2:
                ref=C.CLEAN/'primary'/cohort.name;E.verify_old(loop,ref,'shared_async')
                from scripts.journal_senior_relocated import equal
                saved=torch.load(ref/'shared_async_probe_scores_and_states.pt',map_location='cpu',weights_only=False)
                equal({'probe_scores':observer.rows,'checkpoint_states':observer.states},saved);matched.append(dataset)
            else:finite.append([dataset,g])
        del data
    E.write(out/'verification.json',{'state':'passed','exact_reference_datasets':matched,'finite_alternative_cases':finite,
        'source_sha256':E.sha(__file__),'new_sanitizations':0,'no_outcome_based_parameter_selection':True})
    print('Clean group pilot passed two exact G2 references and six finite alternatives.')


def run():
    device=get_device();p=E.read(STUDY/'protocol.json');check_sources(p)
    assert E.read(STUDY/'pilot/verification.json')['state']=='passed'
    out=STUDY/'runs';out.mkdir(exist_ok=False);done=[]
    E.write(out/'status.json',{'state':'starting','completed':done})
    try:
        args=E.bargs(False)
        for dataset in p['datasets']:
            data=E.B.load_data(Path('data/cache')/dataset/'resnet18',args,device)
            for seed in p['seeds']:
                for eps in p['epsilons']:
                    cohort=out/f'{dataset}_s{seed}_eps{eps:g}'
                    boot,cal,streams,ledger,_,_=E.B.prepare(data,args,eps if eps>0 else None,seed,cohort)
                    streams=C.filter_streams(dataset,data,streams)
                    streams,probes,thresholds,ends,audit=E.S.probes_and_streams(data,streams)
                    torch.save(audit,cohort/'probe_partition.pt')
                    cfg,cls=E.S.config_for('shared_async',p['period'])
                    for g in GROUPS:
                        name=f'groups{g}';identity=[dataset,seed,eps,name]
                        E.write(out/'status.json',{'state':'running','current':identity,'completed':done})
                        observer=E.S.RetentionObserver(probes,thresholds,ends);set_seed(seed);start=time.perf_counter()
                        config=replace(cfg,group_count=g)
                        loop=E.S.instrumented_loop(boot,cal,streams,config,seed,observer,cls)
                        metrics,scores=E.B.evaluate(loop,data,{},{});ret=E.retention_metrics(observer,data)
                        r={'dataset':dataset,'seed':seed,'epsilon_setting':eps,'group_count':g,'method':name,
                           'config':asdict(config),'privacy':ledger,'metrics_public_benchmark_not_dp':metrics,
                           'retention':ret,'mechanisms':loop['summary'],
                           'candidate_download_bytes':(g-1)*config.dim*2*4*loop['summary']['windows'],
                           'probe_partition_sha256':E.sha(cohort/'probe_partition.pt'),
                           'cached_loop_and_probe_seconds':time.perf_counter()-start}
                        E.write(cohort/(name+'.json'),r)
                        for key in ['protected_client_trace','protected_server_trace','protected_alert_trace']:
                            E.write(cohort/(name+'_'+key+'.json'),loop[key])
                        torch.save(scores,cohort/(name+'_public_benchmark_scores.pt'))
                        torch.save({'probe_scores':observer.rows,'checkpoint_states':observer.states},cohort/(name+'_probe_scores_and_states.pt'))
                        done.append(identity);print('CLEAN GROUP '+str(len(done))+'/270',flush=True)
            del data
        E.write(out/'status.json',{'state':'complete','completed':done,'new_sanitizations':0})
    except BaseException:
        E.write(out/'status.json',{'state':'failed','completed':done,'error':traceback.format_exc()});raise


def analyze():
    get_device();p=E.read(STUDY/'protocol.json');check_sources(p)
    s=E.read(STUDY/'runs/status.json')
    expected={(d,z,e,f'groups{g}') for d in p['datasets'] for z in p['seeds'] for e in p['epsilons'] for g in GROUPS}
    assert s['state']=='complete' and len(s['completed'])==270 and set(map(tuple,s['completed']))==expected
    reference_summary=E.read(C.CLEAN/'final_analysis/analysis_summary.json');assert reference_summary['verified_identities']==1620
    anchors=E.read(C.CLEAN/'final_analysis/ANCHORED_RETENTION_MATRICES.json')
    values={};hashes={};matrices={};mechanisms=[]
    for d in p['datasets']:
        labels=torch.load(Path('data/cache')/d/'resnet18/test_labels.pt',map_location='cpu',weights_only=False)
        for z in p['seeds']:
            for e in p['epsilons']:
                cohort=f'{d}_s{z}_eps{e:g}';ref=C.CLEAN/'primary'/cohort
                r=E.read(ref/'shared_async.json');anchor=anchors[f'{d}/{z}/{e:g}/shared_async']
                values[d,z,e,2]={'prequential_auc':r['metrics_public_benchmark_not_dp']['auc'],
                    'normal_fpr_increase':r['retention']['summary']['normal_fpr_increase'],
                    'anchored_normal_forgetting':anchor['anchored_normal_forgetting']}
                for g in GROUPS:
                    folder=STUDY/'runs'/cohort;name=f'groups{g}';path=folder/(name+'.json');r=E.read(path)
                    assert [r['dataset'],r['seed'],r['epsilon_setting'],r['group_count']]==[d,z,e,g]
                    assert E.sha(folder/'protected_moments.pt')==E.sha(ref/'protected_moments.pt')
                    assert E.sha(folder/'probe_partition.pt')==E.sha(ref/'probe_partition.pt')
                    blob=torch.load(folder/(name+'_probe_scores_and_states.pt'),map_location='cpu',weights_only=False)
                    anchor=A.anchored(blob['probe_scores'],labels);matrices[f'{d}/{z}/{e:g}/{g}']=anchor
                    values[d,z,e,g]={'prequential_auc':r['metrics_public_benchmark_not_dp']['auc'],
                        'normal_fpr_increase':r['retention']['summary']['normal_fpr_increase'],
                        'anchored_normal_forgetting':anchor['anchored_normal_forgetting']}
                    hashes[str(path.relative_to(STUDY))]=E.sha(path)
                    trace=E.read(folder/(name+'_protected_client_trace.json'));server=E.read(folder/(name+'_protected_server_trace.json'))
                    mechanisms.append({'dataset':d,'seed':z,'epsilon':e,'group_count':g,
                        'event_rate':float(np.mean([x['drift_event'] for x in trace])),
                        'admission_rate':float(np.mean([x['admitted'] for x in trace])),
                        'update_rate':float(np.mean([x['did_update'] for x in trace])),
                        'sum_parameter_delta_norm':sum(x['parameter_delta_norm'] for x in trace),
                        'mean_staleness':float(np.mean([x['model_version_staleness'] for x in server])) if server else 0.,
                        'prototype_growth_events':sum(x['prototypes_after']>x['prototypes_before'] for x in trace),
                        'candidate_download_bytes':r['candidate_download_bytes']})
    rows=[];tables={}
    for x in p['comparisons']:
        d,e,g,k=x['dataset'],x['epsilon_setting'],x['group_count'],x['endpoint']
        a=[values[d,z,e,2][k] for z in p['seeds']];b=[values[d,z,e,g][k] for z in p['seeds']]
        if any(v is None for v in a+b):
            row={'name':k+f':G2_minus_G{g}','dataset':d,'epsilon_setting':e,'difference':None,
                 't_p_two_sided':None,'wilcoxon_p_two_sided':None,'reason':'undefined complete-cohort endpoint'}
        else:row=contrast(k+f':G2_minus_G{g}',a,b,d,e)
        row['endpoint']=k;row['comparator_groups']=g;rows.append(row)
    assert len(rows)==54;holm(rows)
    for d in p['datasets']:
        for e in p['epsilons']:
            for g in [2]+GROUPS:
                tables[f'{d}/eps{e:g}/G{g}']={}
                for k in ENDPOINTS:
                    v=[values[d,z,e,g][k] for z in p['seeds']]
                    tables[f'{d}/eps{e:g}/G{g}'][k]=estimate(v) if all(x is not None for x in v) else None
    out=STUDY/'analysis';out.mkdir(exist_ok=False)
    E.write(out/'ANCHORED_RETENTION_MATRICES.json',matrices)
    E.write(out/'analysis_summary.json',{'verified_identities':270,'shared_G2_reference_identities':90,
        'tables':tables,'comparisons':rows,'mechanisms':mechanisms,'result_hashes':hashes,
        'protocol_sha256':E.sha(STUDY/'protocol.json'),'new_sanitizations':0,
        'limits':p['limits'],'no_group_selection_from_outcomes':True})
    print('Complete clean G sensitivity:270 alternatives,90 G2 references,54 separate contrasts.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['register','pilot','run','analyze']);args=ap.parse_args()
    globals()[args.action]()
