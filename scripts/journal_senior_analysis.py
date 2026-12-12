"""Registered endpoint/data-unit analyses on the college GPU host only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from scripts.journal_integrated_analysis import estimate,contrast,holm
from scripts.journal_senior_extension import ROOT,PRIMARY,NAMES,sha,read,write
from sentinel.utils import get_device


def spec(root):
    p=read(root/'protocol.json');path=root/'INFERENCE_SPECIFICATION.json'
    assert not path.exists()
    rows=[]
    for d in p['datasets']:
        for e in p['epsilons']:
            for m in NAMES:
                if m=='shared_async':continue
                for endpoint in ['prequential_auc','normal_fpr_increase','anchored_normal_forgetting']:
                    rows.append({'dataset':d,'epsilon_setting':e,'reference':'shared_async','comparator':m,'endpoint':endpoint})
    assert len(rows)==306
    write(path,{'registered_before_final_runs':True,'analysis_source_sha256':sha(__file__),
        'comparisons':rows,'family_size':306,'correction':'one global306 family separately for two-sided paired t and Wilcoxon',
        'missing':'Any missing/undefined endpoint in a15-seed cohort -> no survivor-only test; family slot retained',
        'anchor_definition':'At each snapshot compare normal probes of a condition with the fixed same-client held-out anomaly-probe scores. Labels applied only by external evaluator. Not within-condition anomaly discrimination.',
        'anchor_forgetting':'mean across client/old normal conditions of max prior anchored AUROC after condition acquisition minus final; phase0 is initialized known normal',
        'anchor_motivation':'Development coverage check revealed one-class earlier phases; endpoint fixed before final run, no outcome-selected thresholds or phase regrouping',
        'data_unit':'Seed-average paired per-video AUROC effects resampled by verified dataset scene prefix when possible, otherwise video. Descriptive percentile intervals; no frame/seed-video pseudoreplication',
        'old_inference':'Reuse original40 family unchanged. New retrospective data-unit summaries do not transform old outcomes into fresh confirmation',
        'interpretation':'raw percentage-point effects, no posthoc equivalence margin; negative/null results and constant deterministic repeats retained'})
    print(json.dumps({'frozen_spec':str(path),'family_size':306}))


def anchored(rows,labels):
    grouped=defaultdict(list)
    for row in rows:grouped[row['client'],row['stage']].append(row)
    matrix=[]
    for (cid,stage),items in grouped.items():
        anchors=[];normals=defaultdict(list)
        for row in items:
            scores=row['scores'].numpy()
            if row['kind']=='historical_normal':normals[0].append(scores)
            else:
                y=labels[row['rows']].numpy()
                if (y>0).any():anchors.append(scores[y>0])
                if (y==0).any():normals[row['phase']].append(scores[y==0])
        reference=np.concatenate(anchors) if anchors else np.empty(0)
        for phase,values in normals.items():
            normal=np.concatenate(values)
            auc=float(roc_auc_score(np.r_[np.zeros(len(normal)),np.ones(len(reference))],np.r_[normal,reference])) if len(reference) else None
            matrix.append({'client':cid,'stage':stage,'normal_condition_phase':phase,'normal_count':len(normal),
                           'fixed_anomaly_count':len(reference),'anchored_auc':auc})
    forget=[];transfer=[];initial_change=[]
    for cid in sorted({r['client'] for r in matrix}):
        last=max(r['stage'] for r in matrix if r['client']==cid)
        for phase in sorted({r['normal_condition_phase'] for r in matrix if r['client']==cid}):
            cell=[r for r in matrix if r['client']==cid and r['normal_condition_phase']==phase]
            final=next((r for r in cell if r['stage']==last),None)
            prior=[r['anchored_auc'] for r in cell if phase<=r['stage']<last and r['anchored_auc'] is not None]
            first=next((r for r in cell if r['stage']==phase),None)
            if final and final['anchored_auc'] is not None:
                if prior:forget.append(max(prior)-final['anchored_auc'])
                if first and first['anchored_auc'] is not None:
                    transfer.append(final['anchored_auc']-first['anchored_auc'])
                    if phase==0:initial_change.append(final['anchored_auc']-first['anchored_auc'])
    return {'matrix':matrix,'anchored_normal_forgetting':float(np.mean(forget)) if forget else None,
        'anchored_backward_transfer':float(np.mean(transfer)) if transfer else None,
        'initial_normal_auc_change':float(np.mean(initial_change)) if initial_change else None,
        'eligible_old_client_conditions':len(forget),
        'scope':'normal-condition retention against fixed held-out same-client anomaly anchors; not semantic task labels or within-condition anomaly AUC'}


def metadata(root):
    """Join cached ShanghaiTech clip indices to original sorted frame directories."""
    from scripts.cache_shanghaitech import _find
    folder=Path('data/shanghaitech')
    cache=Path('data/cache/shanghaitech/resnet18')
    result={'mapping':{},'scope':'scene prefix from original dataset directory names, not virtual client IDs'}
    for split in ['train','test']:
        frames=_find(folder/split,'frames');assert frames is not None
        meta=torch.load(cache/(split+'_meta.pt'),weights_only=False,map_location='cpu')['clip']
        label_dir=_find(folder/split,'label') if split=='test' else None
        labels=torch.load(cache/'test_labels.pt',weights_only=False,map_location='cpu').numpy() if split=='test' else None
        mapping={};issues=[]
        for i,p in enumerate(sorted([d for d in frames.iterdir() if d.is_dir()],key=lambda p:p.name)):
            rows=torch.nonzero(meta==i,as_tuple=True)[0].numpy();n=len(list(p.glob('*.jpg')))
            if not n and not len(rows):continue
            if n!=len(rows):issues.append({'clip':i,'directory':p.name,'raw_frames':n,'cached_frames':len(rows)});continue
            row={'directory':p.name,'scene_prefix':p.name.split('_')[0],'frames':n}
            if split=='test':
                lp=label_dir/(p.name+'.npy') if label_dir else None
                if lp is None or not lp.exists():row['label_file_missing']=True
                else:
                    y=np.load(lp).reshape(-1);expected=np.zeros(n,dtype=int);expected[:min(n,len(y))]=(y[:min(n,len(y))]!=0)
                    row['labels_exactly_match']=bool(np.array_equal(expected,labels[rows]));row['label_sha256']=sha(lp)
                    if not row['labels_exactly_match']:issues.append({'clip':i,'label_mismatch':True})
            mapping[str(i)]=row
        covered=set(mapping)==set(map(str,meta.unique().tolist()))
        result[split]={'mapping':mapping,'issues':issues,'all_cached_clips_joined':covered,
            'verified':covered and not issues,'scenes':sorted({v['scene_prefix'] for v in mapping.values()})}
    write(root/'DATA_UNIT_MAPPING.json',result)
    return result


def data_units(records,mapping):
    contrasts=[('shared_async','local_gated'),('shared_async','async_clustered'),('async_clustered','async_gated'),
               ('async_gated','async_every'),('shared_async','sync_gated'),('shared_async','frozen')]
    output=[];rng=np.random.default_rng(20261021)
    for d in ['avenue','shanghaitech']:
        for e in [2.,8.,0.]:
            for a,b in contrasts:
                units=defaultdict(list)
                for s in range(15):
                    aa=records[d,s,e,a]['metrics_public_benchmark_not_dp']['per_video']
                    bb=records[d,s,e,b]['metrics_public_benchmark_not_dp']['per_video']
                    assert set(aa)==set(bb)
                    for v in aa:
                        if aa[v]['auc'] is not None and bb[v]['auc'] is not None:units[v].append(aa[v]['auc']-bb[v]['auc'])
                mean_differences={v:float(np.mean(x)) for v,x in units.items()}
                clusters=defaultdict(list)
                for v,x in mean_differences.items():
                    key=mapping['test']['mapping'][v]['scene_prefix'] if d=='shanghaitech' and mapping['test']['verified'] else v
                    clusters[key].append(x)
                # Equal weight per original scene; videos retain their nested identity.
                values=np.asarray([np.mean(x) for x in clusters.values()]);n=len(values)
                ci=None
                if n>=2:
                    draws=values[rng.integers(n,size=(10000,n))].mean(1);ci=np.percentile(draws,[2.5,97.5]).tolist()
                output.append({'dataset':d,'epsilon':e,'contrast':a+'_minus_'+b,'video_differences':mean_differences,
                    'valid_videos':len(units),'total_evaluated_videos':len(aa),'clusters':n,
                    'cluster_unit':'scene prefix' if d=='shanghaitech' and mapping['test']['verified'] else 'video',
                    'cluster_macro_difference':float(values.mean()) if n else None,'descriptive_cluster_ci95':ci,
                    'limits':'retrospective fixed benchmark; frames and15 seeds are not independent camera histories; undefined one-class video AUC excluded explicitly'})
    return output


def existing(root):
    get_device();dest=root/'existing_evidence';dest.mkdir(exist_ok=False)
    p=read(PRIMARY/'protocol.json');analysis=read(PRIMARY/'analysis_summary.json')
    assert read(PRIMARY/'status.json')['state']=='complete' and analysis['verified_runs']==720
    fields=['auc','ap','block_alert_auc','update_fraction','application_payload_bytes','prototype_growth_events','stale_arrivals']
    with (dest/'ALL_EIGHT_ARMS.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['dataset/epsilon/method']+[x+' mean' for x in fields])
        for key,row in analysis['tables'].items():writer.writerow([key]+[row[x]['mean'] for x in fields])
    assert len(analysis['tables'])==48
    write(dest/'ORIGINAL_40_CONTRASTS.json',analysis['comparisons'])
    mapping=metadata(dest);records={};mechanisms=[];ledgers={}
    for d in p['datasets']:
        for s in p['seeds']:
            for e in p['epsilons']:
                folder=PRIMARY/f'{d}_s{s}_eps{e:g}'
                ledger=read(folder/'privacy_ledger.json');ledgers[f'{d}/{s}/{e:g}']=ledger
                for m in p['methods']:
                    r=read(folder/(m+'.json'));records[d,s,e,m]=r
                    if m!='shared_async':continue
                    trace=read(folder/(m+'_protected_client_trace.json'));server=read(folder/(m+'_protected_server_trace.json'))
                    groups=defaultdict(list)
                    for row in server:groups[row['client']].append(row['group'])
                    mechanisms.append({'dataset':d,'seed':s,'epsilon':e,'method':m,
                        'event_rate':float(np.mean([x['drift_event'] for x in trace])),
                        'admission_rate':float(np.mean([x['admitted'] for x in trace])),
                        'update_rate':float(np.mean([x['did_update'] for x in trace])),
                        'mean_protected_d':float(np.mean([x['d'] for x in trace])),
                        'growth':sum(x['prototypes_after']>x['prototypes_before'] for x in trace),
                        'transmitted_group_switches':sum(sum(a!=b for a,b in zip(v,v[1:])) for v in groups.values()),
                        'mean_staleness':float(np.mean([x['model_version_staleness'] for x in server])) if server else 0.,
                        'limits':'group switches concern transmitted update packets, not every routing/download decision; associations not causal proof'})
    write(dest/'VIDEO_SCENE_UNCERTAINTY.json',data_units(records,mapping))
    follow=Path('results/eval/journal_remaining_20261020/surveillance_primary')
    for d in p['datasets']:
        for s in p['seeds']:
            for e in p['epsilons']:
                for m in ['groups1','groups3','groups4']:
                    folder=follow/f'{d}_s{s}_eps{e:g}';r=read(folder/(m+'.json'))
                    trace=read(folder/(m+'_protected_client_trace.json'))
                    mechanisms.append({'dataset':d,'seed':s,'epsilon':e,'method':m,
                        'event_rate':float(np.mean([x['drift_event'] for x in trace])),
                        'admission_rate':float(np.mean([x['admitted'] for x in trace])),
                        'update_rate':float(np.mean([x['did_update'] for x in trace])),
                        'auc':r['metrics_public_benchmark_not_dp']['auc'],
                        'growth':sum(x['prototypes_after']>x['prototypes_before'] for x in trace)})
    write(dest/'SENSITIVITY_MECHANISM_TRACES.json',mechanisms);write(dest/'ACTUAL_PRIVACY_LEDGERS.json',ledgers)
    receipt={'complete':True,'old_primary_runs':720,'table_rows':48,'original_contrast_count':len(analysis['comparisons']),
        'data_unit_comparisons':36,'fresh_model_runs':0,'new_sanitizations':0,
        'files':{x.name:sha(x) for x in dest.iterdir() if x.is_file()}}
    write(dest/'verification.json',receipt);print(json.dumps(receipt))


def final(root):
    get_device();p=read(root/'protocol.json');specification=read(root/'INFERENCE_SPECIFICATION.json')
    assert sha(__file__)==specification['analysis_source_sha256'],'Analysis code changed after specification'
    folder=root/'primary';status=read(folder/'status.json');assert status['state']=='complete'
    expected={(d,s,e,m) for d in p['datasets'] for s in p['seeds'] for e in p['epsilons'] for m in p['methods']}
    assert len(expected)==1620 and set(map(tuple,status['completed']))==expected and len(status['completed'])==1620
    values={};tables={};hashes={};anchored_results={}
    for d in p['datasets']:
        labels=torch.load(Path('data/cache')/d/'resnet18/test_labels.pt',map_location='cpu',weights_only=False)
        for s in p['seeds']:
            for e in p['epsilons']:
                cohort=folder/f'{d}_s{s}_eps{e:g}';old=PRIMARY/cohort.name
                assert sha(cohort/'protected_moments.pt')==sha(old/'protected_moments.pt')
                audit=torch.load(cohort/'probe_partition.pt',map_location='cpu',weights_only=False)
                assert not set(audit['mixed_probe_test_ids']).intersection(audit['adapt_test_ids'])
                for m in p['methods']:
                    path=cohort/(m+'.json');r=read(path);assert [r['dataset'],r['seed'],r['epsilon_setting'],r['method']]==[d,s,e,m]
                    assert r['probe_partition_sha256']==sha(cohort/'probe_partition.pt')
                    trace=read(cohort/(m+'_protected_client_trace.json'))
                    assert len(trace)==r['mechanisms']['windows'] and sum(x['did_update'] for x in trace)==r['mechanisms']['updates']
                    blob=torch.load(cohort/(m+'_probe_scores_and_states.pt'),map_location='cpu',weights_only=False)
                    a=anchored(blob['probe_scores'],labels);anchored_results[f'{d}/{s}/{e:g}/{m}']=a
                    r['endpoints']={'prequential_auc':r['metrics_public_benchmark_not_dp']['auc'],
                        'normal_fpr_increase':r['retention']['summary']['normal_fpr_increase'],
                        'anchored_normal_forgetting':a['anchored_normal_forgetting']}
                    values[d,s,e,m]=r;hashes[str(path.relative_to(root))]=sha(path)
    comparisons=[]
    for x in specification['comparisons']:
        a=[values[x['dataset'],s,x['epsilon_setting'],x['reference']]['endpoints'][x['endpoint']] for s in p['seeds']]
        b=[values[x['dataset'],s,x['epsilon_setting'],x['comparator']]['endpoints'][x['endpoint']] for s in p['seeds']]
        name=x['endpoint']+':shared_minus_'+x['comparator']
        if any(v is None for v in a+b):
            c={'name':name,'dataset':x['dataset'],'epsilon_setting':x['epsilon_setting'],'difference':None,
                't_p_two_sided':None,'wilcoxon_p_two_sided':None,'reason':'undefined endpoint in complete cohort; no survivor-only inference'}
        else:c=contrast(name,a,b,x['dataset'],x['epsilon_setting'])
        c['endpoint']=x['endpoint'];comparisons.append(c)
    assert len(comparisons)==306;holm(comparisons)
    for d in p['datasets']:
        for e in p['epsilons']:
            for m in p['methods']:
                runs=[values[d,s,e,m] for s in p['seeds']];row={}
                for endpoint in runs[0]['endpoints']:
                    v=[x['endpoints'][endpoint] for x in runs]
                    row[endpoint]=estimate(v) if all(x is not None for x in v) else None
                row['ap']=estimate([r['metrics_public_benchmark_not_dp']['ap'] for r in runs])
                row['updates']=estimate([r['mechanisms']['updates'] for r in runs])
                row['application_bytes']=estimate([sum(r['mechanisms'][k] for k in ['initialization_payload_bytes','stream_upload_payload_bytes','stream_download_model_bytes','protected_alert_payload_bytes'])+r['candidate_download_bytes'] for r in runs])
                tables[f'{d}/eps{e:g}/{m}']=row
    out=root/'final_analysis';out.mkdir(exist_ok=False)
    write(out/'ANCHORED_RETENTION_MATRICES.json',anchored_results)
    write(out/'analysis_summary.json',{'verified_identities':1620,'tables':tables,'comparisons':comparisons,'result_hashes':hashes,
        'spec_sha256':sha(root/'INFERENCE_SPECIFICATION.json'),'no_new_sanitization':True,
        'limits':['assessment-driven known benchmarks','same-video block probes','anchored normal discrimination is not within-condition anomaly discrimination',
                  'procedural seeds are not independent cameras','equal budget ceilings do not equal actual method memory','null/negative/undefined outcomes retained']})
    print(json.dumps({'analysis':'complete','identities':1620,'comparisons':306,'tables':len(tables)}))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['spec','existing','final']);ap.add_argument('--root',type=Path,default=ROOT)
    args=ap.parse_args();get_device();globals()[args.action](args.root)
