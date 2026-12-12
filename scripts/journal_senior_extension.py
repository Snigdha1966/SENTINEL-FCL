"""College-GPU-only retained-probe and component studies, registered 21 October.

No new privatization; all methods in a cohort reuse the exact archived releases.
Labels are loaded only by external evaluation after a label-free loop completes.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score

from scripts import journal_integrated_benchmark as B
from scripts import journal_senior_runtime as S
from sentinel.critical_revision import pipeline as P
from sentinel.utils import get_device,set_seed

ROOT=Path('results/eval/journal_senior_20261021')
PRIMARY=Path('results/eval/journal_critical_20261020/primary')
DEVELOPMENT=Path('results/eval/journal_critical_20261020/development_full_v3')
EXTRA=['drift_periodic','periodic_drift','periodic_periodic','miss_all','miss_alternate','delay4','extra10',
       'frozen_gaussian','frozen_knn','adwin_d']
NAMES=B.METHODS+EXTRA
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False))


def source_files():
    paths=(list(Path('sentinel/critical_revision').glob('*.py'))+
        [Path('sentinel/modules/m1_drift_sentinel.py'),Path('scripts/journal_integrated_benchmark.py'),
         Path('scripts/journal_surveillance_followup.py'),Path('scripts/journal_senior_runtime.py'),Path(__file__)])
    return sorted({p.resolve().relative_to(Path.cwd().resolve()) for p in paths})


def register(root):
    assert not root.exists(),'Never overwrite an extension protocol'
    p=read(PRIMARY/'protocol.json')
    for name,h in p['source_sha256'].items():assert sha(name)==h,('Measured source changed',name)
    clocks=[]
    for dataset in p['datasets']:
        path=DEVELOPMENT/f'{dataset}_s9001_eps8/shared_async.json'
        r=read(path);m=r['mechanisms']
        clocks.append({'path':str(path),'sha256':sha(path),'events':m['drift_events'],'windows':m['windows']})
    # Only development event counters, never outer AUC or category counts.
    events=sum(x['events'] for x in clocks);windows=sum(x['windows'] for x in clocks)
    period=max(1,min(200,int(np.ceil(windows/max(1,events)))))
    sources={str(p):sha(p) for p in source_files()}
    protocol={'registered_date':'2026-10-21 Asia/Calcutta','scope':'assessment-driven extension; prior outer outcomes known',
        'datasets':['avenue','shanghaitech'],'seeds':list(range(15)),'epsilons':[2.,8.,0.],
        'methods':NAMES,'expected_final_identities':len(NAMES)*2*3*15,'period':period,
        'period_rule':'ceil(total development shared drift events inverse rate), capped 1..200; protected event counters only',
        'development_clock_inputs':clocks,'source_sha256':sources,'primary_protocol_sha256':sha(PRIMARY/'protocol.json'),
        'pruning':'Reserve every fifth fixed test block (b mod 5=4) as evaluation-only probes; do not reblock or resanitize',
        'normal_probes':'train b mod 5=4, at most64 fixed evenly spaced rows/video, never fitted/calibrated/sanitized',
        'threshold':'initial local combined/method-specific normal calibration score99th percentile; evaluation-only and frozen',
        'phase':'per-client whole-video IDs divided in order into up to four public evaluation stages; no phase labels enter learning',
        'checkpoints':'initial state and after each client completes a whole-video phase, no extra receives/downloads/drains',
        'metrics':['prequential AUC/AP','historical normal FPR and score change','mixed held-out phase AUC/AP',
                   'max-past minus final forgetting','backward transfer','worst-client utility','application bytes','updates'],
        'new_sanitizations':0,'inference':'new family fixed in analysis specification before final run; original40 contrast results unchanged',
        'native_clap':'pending external input; excluded from this registered run',
        'limits':['same-video block probes are not independent camera histories',
                  'old evaluation videos and labels have been inspected; no newly untouched generalization claim',
                  'fault variants preserve prior joint d/event interventions','common budgets are not equal realized costs',
                  'probe metrics and raw benchmark data are not DP outbound releases',
                  'this pruned stream is separate from the original720-run primary cohort']}
    root.mkdir(parents=True)
    write(root/'protocol.json',protocol)
    for name in sources:
        dest=root/'used_sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,dest)
    print(json.dumps({'registered':str(root),'identities':protocol['expected_final_identities'],'period':period,'source_files':len(sources)}))


def bargs(pilot=False):
    return argparse.Namespace(dim=16,clients=4,block_size=128,delta=1e-6,pilot=pilot,pilot_windows=100000,
        protected_input_root=DEVELOPMENT if pilot else PRIMARY)


def retention_metrics(observer,data):
    # No labels were accessible to clients, selection, dispatch or observer.
    labels=torch.load(data['cache']/'test_labels.pt',map_location='cpu',weights_only=False)
    records=[]
    grouped={}
    for row in observer.rows:
        cid,stage=row['client'],row['stage'];scores=row['scores'].numpy()
        item={k:v for k,v in row.items() if k not in ['rows','scores']}
        item.update(n=len(scores),mean_score=float(np.mean(scores)),auc=None,ap=None)
        y=np.zeros(len(scores),dtype=int) if row['kind']=='historical_normal' else labels[row['rows']].numpy()
        normal=(y==0)
        item.update(normal_count=int(normal.sum()),anomaly_count=int((~normal).sum()),
            normal_fpr=float(np.mean(scores[normal]>row['threshold'])) if normal.any() else None)
        if len(np.unique(y))==2:item.update(auc=float(roc_auc_score(y,scores)),ap=float(average_precision_score(y,scores)))
        records.append(item)
        grouped.setdefault((cid,stage,row['kind'],row['phase']),[]).append((y,scores,row['threshold']))
    phase_metrics=[]
    for (cid,stage,kind,phase),items in grouped.items():
        y=np.concatenate([x[0] for x in items]);scores=np.concatenate([x[1] for x in items]);normal=(y==0)
        phase_metrics.append({'client':cid,'stage':stage,'kind':kind,'condition_phase':phase,'n':len(y),
            'normal_count':int(normal.sum()),'anomaly_count':int((~normal).sum()),
            'normal_fpr':float(np.mean(scores[normal]>items[0][2])) if normal.any() else None,
            'mean_score':float(scores.mean()),'auc':float(roc_auc_score(y,scores)) if len(np.unique(y))==2 else None,
            'ap':float(average_precision_score(y,scores)) if len(np.unique(y))==2 else None})
    fpr_changes=[];forgetting=[];backward=[];final_aucs=[]
    for cid in observer.probes:
        stages=sorted({x['stage'] for x in phase_metrics if x['client']==cid});last=stages[-1]
        normal=[x for x in phase_metrics if x['client']==cid and x['kind']=='historical_normal']
        initial=next((x for x in normal if x['stage']==0),None);final=next((x for x in normal if x['stage']==last),None)
        if initial and final:fpr_changes.append(final['normal_fpr']-initial['normal_fpr'])
        mixed=[x for x in phase_metrics if x['client']==cid and x['kind']=='mixed']
        for phase in sorted({x['condition_phase'] for x in mixed}):
            history=[x for x in mixed if x['condition_phase']==phase and phase<=x['stage']<last and x['auc'] is not None]
            final=next((x for x in mixed if x['condition_phase']==phase and x['stage']==last),None)
            at_acquisition=next((x for x in mixed if x['condition_phase']==phase and x['stage']==phase),None)
            if final and final['auc'] is not None:
                final_aucs.append(final['auc'])
                if history:forgetting.append(max(x['auc'] for x in history)-final['auc'])
                if phase<last and at_acquisition and at_acquisition['auc'] is not None:backward.append(final['auc']-at_acquisition['auc'])
    return {'records':records,'phase_metrics':phase_metrics,'summary':{
        'normal_fpr_increase':float(np.mean(fpr_changes)) if fpr_changes else None,
        'normal_clients':len(fpr_changes),'mixed_average_forgetting':float(np.mean(forgetting)) if forgetting else None,
        'mixed_backward_transfer':float(np.mean(backward)) if backward else None,
        'eligible_old_client_phases':len(forgetting),'worst_final_client_phase_auc':min(final_aucs) if final_aucs else None,
        'scope':'public benchmark probes excluded from this adaptation; same-video holdouts, not independent-camera retention'}}


def verify_old(loop,cohort,method):
    old=read(cohort/(method+'.json'))
    assert loop['summary']==old['mechanisms']
    for short,key in [('client','protected_client_trace'),('server','protected_server_trace'),('alert','protected_alert_trace')]:
        assert loop[key]==read(cohort/(method+'_protected_'+short+'_trace.json'))
    scores=torch.load(cohort/(method+'_public_benchmark_scores.pt'),map_location='cpu',weights_only=False)
    assert torch.equal(torch.cat([r['rows'] for r in loop['local_query_outputs']]),scores['rows'])
    assert torch.equal(torch.cat([r['scores'] for r in loop['local_query_outputs']]),scores['scores'])


def pilot(root):
    device=get_device();p=read(root/'protocol.json');folder=root/'pilot_v1';folder.mkdir(exist_ok=False)
    args=bargs(True);results=[]
    for dataset in p['datasets']:
        data=B.load_data(Path('data/cache')/dataset/'resnet18',args,device)
        cohort=folder/f'{dataset}_s9001_eps8'
        boot,cal,streams,ledger,_,_=B.prepare(data,args,8.,9001,cohort)
        # All8 original methods: exact score/trace/summary match on archived inputs.
        for method in B.METHODS:
            cfg,cls=S.config_for(method,p['period']);set_seed(9001)
            observed=S.instrumented_loop(boot,cal,streams,cfg,9001,client_class=cls)
            verify_old(observed,DEVELOPMENT/cohort.name,method)
        new,probes,thresholds,ends,audit=S.probes_and_streams(data,streams)
        write(folder/(dataset+'_probe_counts.json'),{'mixed_rows':len(audit['mixed_probe_test_ids']),
            'normal_rows':len(audit['normal_probe_train_ids']),
            'adapt_rows':len(audit['adapt_test_ids']),'phase_map':audit['phase_by_client_video']})
        for name in ['shared_async','sync_gated']:
            cfg,cls=S.config_for(name,p['period']);set_seed(9001)
            plain=S.instrumented_loop(boot,cal,new,cfg,9001,client_class=cls)
            observer=S.RetentionObserver(probes,thresholds,ends);set_seed(9001)
            checked=S.instrumented_loop(boot,cal,new,cfg,9001,observer,cls)
            S.assert_parity(plain,checked)
        # Validate every alternative mechanically; do not select on outcomes.
        for name in NAMES:
            cfg,cls=S.config_for(name,p['period']);observer=S.RetentionObserver(probes,thresholds,ends)
            set_seed(9001);start=time.perf_counter()
            loop=S.instrumented_loop(boot,cal,new,cfg,9001,observer,cls)
            metrics,scores=B.evaluate(loop,data,{},{});ret=retention_metrics(observer,data)
            assert np.isfinite(scores['scores'].numpy()).all() and observer.rows
            results.append({'dataset':dataset,'method':name,'seconds':time.perf_counter()-start,
                'normal_probes':len(audit['normal_probe_train_ids']),'mixed_probes':len(audit['mixed_probe_test_ids']),
                'probe_records':len(observer.rows),'retention_valid_old_phases':ret['summary']['eligible_old_client_phases']})
        del data
    write(folder/'verification.json',{'state':'passed','all16_archived_reference_matches':True,
        'observer_parity_both_datasets_sync_async':True,'all36_alternatives_finite':True,'results':results,
        'no_performance_selection':True,'new_sanitizations':0})
    print(json.dumps({'pilot':'passed','timings':results},indent=2))


def run(root):
    p=read(root/'protocol.json');assert read(root/'pilot_v1/verification.json')['state']=='passed'
    assert (root/'INFERENCE_SPECIFICATION.json').exists(),'Freeze inference families first'
    for name,h in p['source_sha256'].items():assert sha(name)==h,('Frozen source changed',name)
    device=get_device();folder=root/'primary';folder.mkdir(exist_ok=False);completed=[]
    write(folder/'status.json',{'state':'starting','completed':completed})
    args=bargs(False)
    try:
        for dataset in p['datasets']:
            data=B.load_data(Path('data/cache')/dataset/'resnet18',args,device)
            shutil.copyfile(PRIMARY/(dataset+'_partition.json'),folder/(dataset+'_partition.json'))
            for seed in p['seeds']:
                for eps in p['epsilons']:
                    cohort=folder/f'{dataset}_s{seed}_eps{eps:g}';start=time.perf_counter()
                    boot,cal,streams,ledger,_,_=B.prepare(data,args,eps if eps>0 else None,seed,cohort)
                    new,probes,thresholds,ends,audit=S.probes_and_streams(data,streams)
                    torch.save(audit,cohort/'probe_partition.pt')
                    for name in p['methods']:
                        write(folder/'status.json',{'state':'running','current':[dataset,seed,eps,name],'completed':completed})
                        cfg,cls=S.config_for(name,p['period']);observer=S.RetentionObserver(probes,thresholds,ends)
                        set_seed(seed);start=time.perf_counter()
                        loop=S.instrumented_loop(boot,cal,new,cfg,seed,observer,cls)
                        metrics,scores=B.evaluate(loop,data,{},{});ret=retention_metrics(observer,data)
                        summary=loop['summary'];candidate_bytes=(cfg.groups-1)*cfg.dim*2*4*summary['windows'] if cfg.federated else 0
                        record={'dataset':dataset,'seed':seed,'epsilon_setting':eps,'method':name,'config':asdict(cfg),
                            'privacy':ledger,'metrics_public_benchmark_not_dp':metrics,'retention':ret,
                            'mechanisms':summary,'candidate_download_bytes':candidate_bytes,
                            'cached_loop_and_probe_seconds':time.perf_counter()-start,
                            'probe_partition_sha256':sha(cohort/'probe_partition.pt')}
                        write(cohort/(name+'.json'),record)
                        for key in ['protected_client_trace','protected_server_trace','protected_alert_trace']:
                            write(cohort/(name+'_'+key+'.json'),loop[key])
                        torch.save(scores,cohort/(name+'_public_benchmark_scores.pt'))
                        torch.save({'probe_scores':observer.rows,'checkpoint_states':observer.states},cohort/(name+'_probe_scores_and_states.pt'))
                        completed.append([dataset,seed,eps,name]);print(json.dumps({'completed':completed[-1],
                            'total':len(completed),'expected':p['expected_final_identities'],'seconds':record['cached_loop_and_probe_seconds']}),flush=True)
            del data
        write(folder/'status.json',{'state':'complete','completed':completed,'new_sanitizations':0})
    except BaseException:
        write(folder/'status.json',{'state':'failed','completed':completed,'error':traceback.format_exc()});raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['register','pilot','run']);parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();get_device();globals()[args.action](args.root)
