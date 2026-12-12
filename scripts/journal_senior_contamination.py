"""Controlled admission counterfactuals on the exact integrated retained stream.

Unrestricted admission is deployable protected postprocessing. The annotated
clean-block oracle is an EXPLICIT NONDEPLOYABLE labeled diagnostic, outside the
label-free system/privacy claim. It never masquerades as a practical baseline.
"""
from __future__ import annotations
import argparse
import inspect
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from scripts import journal_senior_runtime as S
from scripts import journal_integrated_benchmark as B
from scripts.journal_senior_extension import ROOT,read,write,sha,bargs,retention_metrics,source_files
from scripts.journal_senior_analysis import anchored
from scripts.journal_integrated_analysis import estimate,contrast,holm
from sentinel.critical_revision import pipeline as P
from sentinel.utils import get_device,set_seed

STUDY=ROOT/'contamination_counterfactual'
POLICIES=['unrestricted_admission','annotated_clean_block_oracle']


class AdmissionClient(P.ProtectedClient):
    def __init__(self,*args,policy,allowed,**kwargs):
        super().__init__(*args,**kwargs);self.policy=policy;self.allowed=allowed


source=inspect.getsource(P.ProtectedClient.observe)
source='\n'.join(line[4:] if line.startswith('    ') else line for line in source.splitlines())
assert source.count('admitted = incoming <= threshold')==1
source=source.replace('admitted = incoming <= threshold',
    "admitted = True if self.policy=='unrestricted_admission' else (incoming <= threshold and value.key in self.allowed)")
ns=dict(vars(P));exec(compile(source,'<explicit-admission-counterfactual>','exec'),ns)
AdmissionClient.observe=ns['observe']


def register():
    assert not STUDY.exists();STUDY.mkdir()
    paths=source_files()+[Path('scripts/journal_senior_analysis.py'),Path(__file__).resolve().relative_to(Path.cwd())]
    p={'registered_date':'2026-10-21','purpose':'assess direct utility consequences of anomaly admission in the integrated loop',
       'datasets':['avenue','shanghaitech'],'seeds':list(range(15)),'epsilons':[2.,8.,0.],
       'policies':POLICIES,'expected_new_identities':180,'shared_reference':str(ROOT/'primary'),
       'same_pruned_stream_and_probe_rules':True,'same_fixed_protected_caches':True,'new_sanitizations':0,
       'interventions':{'unrestricted_admission':'admission true for every block; same drift gates and all other mechanisms',
           'annotated_clean_block_oracle':'original protected admission AND no annotated anomalous frame in current block; benchmark oracle only'},
       'oracle_boundary':'Requires annotations, not a deployable label-free method or protected-output privacy claim',
       'endpoints':['prequential_auc','normal_fpr_increase','anchored_normal_forgetting','updated_anomaly_fraction'],
       'comparisons':'shared minus each of2 policies x2datasets x3noise settings x4endpoints =48; global Holm separately for paired two-sided t/Wilcoxon',
       'missing':'undefined complete-cohort endpoint retains a no-test family slot; never pool survivors',
       'interpretation':'policy intervention changes admission, fitting, memory and dependent routing together; no pure memory-only causal claim',
       'source_sha256':{str(x):sha(x) for x in paths}}
    write(STUDY/'protocol.json',p)
    for name in p['source_sha256']:
        dest=STUDY/'used_sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,dest)
    print('Registered180 admission counterfactuals and48 contrasts.')


def run():
    dev=get_device();p=read(STUDY/'protocol.json');assert (ROOT/'egress_audit/verification.json').exists()
    for name,h in p['source_sha256'].items():assert sha(name)==h,name
    out=STUDY/'runs';out.mkdir(exist_ok=False);done=[];args=bargs(False)
    try:
        for dataset in p['datasets']:
            data=B.load_data(Path('data/cache')/dataset/'resnet18',args,dev)
            # Oracle-only construction; practical unrestricted/shared loops never see these labels.
            labels=torch.load(data['cache']/'test_labels.pt',map_location='cpu',weights_only=False)
            for seed in p['seeds']:
                for eps in p['epsilons']:
                    cohort=out/f'{dataset}_s{seed}_eps{eps:g}'
                    boot,cal,streams,ledger,_,_=B.prepare(data,args,eps if eps>0 else None,seed,cohort)
                    new,probes,thresholds,ends,audit=S.probes_and_streams(data,streams)
                    allowed={value.key for xs in new for value,query,rows in xs if not bool(labels[rows].any())}
                    for policy in p['policies']:
                        write(out/'status.json',{'state':'running','current':[dataset,seed,eps,policy],'completed':done})
                        factory=lambda *a,**k:AdmissionClient(*a,policy=policy,allowed=allowed if policy.endswith('oracle') else set(),**k)
                        cfg,_=S.config_for('shared_async',read(ROOT/'protocol.json')['period']);observer=S.RetentionObserver(probes,thresholds,ends)
                        set_seed(seed);start=time.perf_counter();loop=S.instrumented_loop(boot,cal,new,cfg,seed,observer,factory)
                        metrics,scores=B.evaluate(loop,data,{},{});ret=retention_metrics(observer,data);a=anchored(observer.rows,labels)
                        r={'dataset':dataset,'seed':seed,'epsilon_setting':eps,'policy':policy,'privacy_cache':ledger,
                           'deployable_label_free':policy=='unrestricted_admission','oracle_annotations':policy.endswith('oracle'),
                           'metrics_public_benchmark_not_dp':metrics,'retention':ret,'anchored_retention':a,
                           'mechanisms':loop['summary'],'seconds':time.perf_counter()-start}
                        write(cohort/(policy+'.json'),r)
                        for key in ['protected_client_trace','protected_server_trace','protected_alert_trace']:write(cohort/(policy+'_'+key+'.json'),loop[key])
                        torch.save({'scores':scores,'probe_scores':observer.rows,'checkpoint_states':observer.states},cohort/(policy+'_scores_and_states.pt'))
                        done.append([dataset,seed,eps,policy]);print('COUNTERFACTUAL '+str(len(done))+'/180',flush=True)
        write(out/'status.json',{'state':'complete','completed':done,'new_sanitizations':0})
    except BaseException:
        write(out/'status.json',{'state':'failed','completed':done,'error':traceback.format_exc()});raise


def analyze():
    get_device();p=read(STUDY/'protocol.json');s=read(STUDY/'runs/status.json');assert s['state']=='complete'
    expected={(d,z,e,m) for d in p['datasets'] for z in p['seeds'] for e in p['epsilons'] for m in p['policies']}
    assert len(expected)==180 and set(map(tuple,s['completed']))==expected and len(s['completed'])==180
    summary=read(ROOT/'final_analysis/analysis_summary.json');anchors=read(ROOT/'final_analysis/ANCHORED_RETENTION_MATRICES.json')
    rows=[];tables={};hashes={}
    for d in p['datasets']:
        for e in p['epsilons']:
            references=[];policies={m:[] for m in POLICIES}
            for seed in p['seeds']:
                cohort=f'{d}_s{seed}_eps{e:g}';reference=read(ROOT/'primary'/cohort/'shared_async.json')
                references.append({'prequential_auc':reference['metrics_public_benchmark_not_dp']['auc'],
                    'normal_fpr_increase':reference['retention']['summary']['normal_fpr_increase'],
                    'anchored_normal_forgetting':anchors[f'{d}/{seed}/{e:g}/shared_async']['anchored_normal_forgetting'],
                    'updated_anomaly_fraction':reference['metrics_public_benchmark_not_dp']['updated_anomaly_fraction']})
                for m in POLICIES:
                    path=STUDY/'runs'/cohort/(m+'.json');r=read(path);hashes[str(path.relative_to(STUDY))]=sha(path)
                    assert r['privacy_cache']['protected_moment_cache_sha256']==reference['privacy']['protected_moment_cache_sha256']
                    if m.endswith('oracle'):assert r['metrics_public_benchmark_not_dp']['updated_anomaly_frames']==0
                    policies[m].append({'prequential_auc':r['metrics_public_benchmark_not_dp']['auc'],
                        'normal_fpr_increase':r['retention']['summary']['normal_fpr_increase'],
                        'anchored_normal_forgetting':r['anchored_retention']['anchored_normal_forgetting'],
                        'updated_anomaly_fraction':r['metrics_public_benchmark_not_dp']['updated_anomaly_fraction']})
            for m in POLICIES:
                table={}
                for endpoint in p['endpoints']:
                    a=[r[endpoint] for r in references];b=[r[endpoint] for r in policies[m]]
                    table[endpoint]=estimate(b) if all(x is not None for x in b) else None
                    if any(x is None for x in a+b):
                        row={'name':endpoint+':shared_minus_'+m,'dataset':d,'epsilon_setting':e,'difference':None,
                             't_p_two_sided':None,'wilcoxon_p_two_sided':None,'reason':'undefined complete-cohort endpoint'}
                    else:row=contrast(endpoint+':shared_minus_'+m,a,b,d,e)
                    row['endpoint']=endpoint;row['oracle_comparator']=m.endswith('oracle');rows.append(row)
                tables[f'{d}/eps{e:g}/{m}']=table
    assert len(rows)==48;holm(rows)
    write(STUDY/'analysis_summary.json',{'verified_new_identities':180,'shared_references':90,'tables':tables,'comparisons':rows,
        'result_hashes':hashes,'scope':'integrated admission-policy counterfactuals; annotated oracle is nondeployable and outside the label-free/private-method claim',
        'limits':['same known videos/probes','joint admission/learning/memory intervention','no guarantee of anomaly-free deployed memory']})
    print('Counterfactual analysis complete:180 new cases,90 references,48 contrasts.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['register','run','analyze']);args=ap.parse_args()
    get_device();globals()[args.action]()
