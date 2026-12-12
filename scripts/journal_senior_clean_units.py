"""Complete-cohort descriptive video/scene summaries; no new fitting or tests.

Run on the college GPU host after the registered clean analyses have finished.
Procedural seeds are averaged inside videos before original scene resampling.
"""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import torch

from scripts import journal_senior_clean as C
from scripts import journal_senior_analysis as A
from scripts import journal_senior_extension as E
from sentinel.utils import get_device


PAIRS = [('shared_async','local_gated'),('shared_async','async_clustered'),
         ('async_clustered','async_gated'),('async_gated','async_every'),
         ('shared_async','sync_gated'),('shared_async','frozen')]


def main():
    get_device()
    root = C.CLEAN; p = E.read(root / 'protocol.json')
    status = E.read(root / 'primary/status.json')
    expected = {(d,s,e,m) for d in p['datasets'] for s in p['seeds'] for e in p['epsilons'] for m in p['methods']}
    assert status['state'] == 'complete' and len(status['completed']) == 1620
    assert set(map(tuple,status['completed'])) == expected
    final = E.read(root / 'final_analysis/analysis_summary.json')
    assert final['verified_identities'] == 1620
    out = root / 'clean_data_units'; out.mkdir(exist_ok=False)
    mapping = E.read(C.OLD / 'existing_evidence/DATA_UNIT_MAPPING.json')
    assert mapping['test']['verified'] and mapping['train']['verified']
    mapping['input_correction'] = p['input_correction']
    E.write(out / 'DATA_UNIT_MAPPING.json', mapping)
    E.write(out / 'protocol.json', {'kind':'descriptive complete clean-cohort companion; no new hypothesis family',
        'source_sha256':E.sha(__file__), 'main_analysis_sha256':E.sha(root/'final_analysis/analysis_summary.json'),
        'cutoff':'same-client method-specific initial normal-calibration score99th percentile saved by the observer',
        'resampling':'paired15-seed average inside video; equal original scenes for ShanghaiTech, videos for Avenue;10000 percentile draws',
        'no_new_fitting_or_sanitization':True,
        'limits':['same known retained benchmark; no new camera population',
                  'one-class videos have undefined AUROC; retained for available FPR/TPR',
                  'no familywise significance claim for descriptive intervals',
                  'old group-count followups include the excluded duplicate and are historical only']})
    records = {}; values = defaultdict(lambda:defaultdict(list)); counts = {}; mechanisms = []
    needed = {m for pair in PAIRS for m in pair}
    for d in p['datasets']:
        meta = torch.load(Path('data/cache')/d/'resnet18/test_meta.pt',map_location='cpu',weights_only=False)
        all_video = meta['video' if 'video' in meta else 'clip']
        video_ids = sorted(all_video.unique().tolist()); client = {v:i%4 for i,v in enumerate(video_ids)}
        for s in p['seeds']:
            for e in p['epsilons']:
                folder = root/'primary'/f'{d}_s{s}_eps{e:g}'; rates = {}
                for m in p['methods']:
                    path = folder/(m+'.json')
                    assert E.sha(path) == final['result_hashes'][str(path.relative_to(root))]
                    r = E.read(path); records[d,s,e,m] = r
                    trace = E.read(folder/(m+'_protected_client_trace.json'))
                    server = E.read(folder/(m+'_protected_server_trace.json')); groups = defaultdict(list)
                    for row in server: groups[row['client']].append(row['group'])
                    mechanisms.append({'dataset':d,'seed':s,'epsilon':e,'method':m,
                        'event_rate':float(np.mean([x['drift_event'] for x in trace])),
                        'admission_rate':float(np.mean([x['admitted'] for x in trace])),
                        'update_rate':float(np.mean([x['did_update'] for x in trace])),
                        'mean_parameter_delta_norm_per_window':float(np.mean([x['parameter_delta_norm'] for x in trace])),
                        'sum_parameter_delta_norm':float(sum(x['parameter_delta_norm'] for x in trace)),
                        'mean_staleness':float(np.mean([x['model_version_staleness'] for x in server])) if server else 0.,
                        'mean_protected_d':float(np.mean([x['d'] for x in trace])),
                        'updated_anomaly_fraction':r['metrics_public_benchmark_not_dp']['updated_anomaly_fraction'],
                        'prototype_growth_events':sum(x['prototypes_after']>x['prototypes_before'] for x in trace),
                        'transmitted_group_switches':sum(sum(a!=b for a,b in zip(xs,xs[1:])) for xs in groups.values()),
                        'scope':'transmitted group changes, not all routing decisions; descriptive association'})
                    if m not in needed: continue
                    initial = [x for x in r['retention']['records'] if x['stage']==0]
                    cuts = {}
                    for x in initial:
                        cid=x['client']; cut=x['threshold']
                        if cid in cuts: assert cuts[cid] == cut
                        cuts[cid]=cut
                    assert set(cuts)==set(range(4))
                    blob=torch.load(folder/(m+'_public_benchmark_scores.pt'),map_location='cpu',weights_only=False)
                    videos=all_video[blob['rows']].numpy(); scores=blob['scores'].numpy(); y=blob['labels'].numpy()
                    assert not (d=='shanghaitech' and 122 in videos)
                    one={}
                    for v in np.unique(videos):
                        take=videos==v; normal=take&(y==0); anomaly=take&(y>0); cut=cuts[client[int(v)]]
                        one[str(v)]={'fpr':float(np.mean(scores[normal]>cut)) if normal.any() else None,
                                     'tpr':float(np.mean(scores[anomaly]>cut)) if anomaly.any() else None}
                        key=d+'/'+str(v); count={'normal':int(normal.sum()),'anomaly':int(anomaly.sum())}
                        if key in counts: assert counts[key]==count
                        counts[key]=count
                    rates[m]=one
                for a,b in PAIRS:
                    assert rates[a].keys()==rates[b].keys()
                    for v in rates[a]:
                        for endpoint in ['fpr','tpr']:
                            x,y=rates[a][v][endpoint],rates[b][v][endpoint]
                            if x is not None and y is not None: values[d,e,a,b,endpoint][v].append(x-y)
    auc=A.data_units(records,mapping); assert len(auc)==36
    E.write(out/'VIDEO_SCENE_AUC.json',auc)
    rows=[];rng=np.random.default_rng(20261021)
    for (d,e,a,b,endpoint),videos in values.items():
        clusters=defaultdict(list);paired={}
        for v,x in videos.items():
            assert len(x)==15
            paired[v]=float(np.mean(x))
            scene=mapping['test']['mapping'][v]['scene_prefix'] if d=='shanghaitech' else v
            clusters[scene].append(paired[v])
        array=np.array([np.mean(x) for x in clusters.values()]);n=len(array)
        ci=np.percentile(array[rng.integers(n,size=(10000,n))].mean(1),[2.5,97.5]).tolist() if n>=2 else None
        rows.append({'dataset':d,'epsilon':e,'contrast':a+'_minus_'+b,'endpoint':endpoint,
            'videos':len(videos),'clusters':n,'cluster_macro_difference':float(array.mean()),
            'descriptive_cluster_ci95':ci,'paired_video_differences':paired})
    assert len(rows)==72
    E.write(out/'VIDEO_SCENE_FPR_TPR.json',{'comparisons':rows,'class_counts':counts})
    E.write(out/'CLEAN_MECHANISM_TRACES.json',mechanisms)
    with (out/'ALL_18_ARMS.csv').open('w',newline='') as f:
        w=csv.writer(f); fields=['prequential_auc','normal_fpr_increase','anchored_normal_forgetting','ap','updates','application_bytes']
        w.writerow(['dataset/epsilon/method']+fields)
        for key,row in final['tables'].items():w.writerow([key]+[row[k]['mean'] if row[k] else None for k in fields])
    E.write(out/'verification.json',{'state':'passed','complete_main_identities':1620,
        'auc_contrasts':36,'fpr_tpr_contrasts':72,'mechanism_records':len(mechanisms),
        'all18_table_cells':len(final['tables']),'new_fitting':0,'new_sanitizations':0,
        'files':{x.name:E.sha(x) for x in out.iterdir() if x.is_file()}})
    print('Complete clean video/scene companion:36 AUC and72 FPR/TPR summaries.')


if __name__=='__main__':main()
