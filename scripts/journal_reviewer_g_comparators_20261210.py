"""Prespecified matched group-count comparator extension (college GPU only).

The completed clean study and shared-arm sensitivity are immutable references.
No group is chosen from evaluation outcomes, and no new protected release is made.
"""
from __future__ import annotations

import argparse
import shutil
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from scripts import journal_senior_extension as E
from scripts import journal_senior_clean as C
from scripts import journal_senior_analysis as A
from scripts.journal_integrated_analysis import estimate, contrast, holm
from scripts.journal_senior_relocated import equal
from sentinel.utils import get_device, set_seed


ROOT = Path('results/eval/journal_reviewer_g_comparators_20261210')
PLAN = Path('docs/journal_revision_20261019/REVIEWER_G_COMPARATOR_REGISTRATION_20261210.md')
ARMS = ('async_clustered', 'drift_periodic')
GROUPS = (1, 3, 4)


def _sources(protocol):
    for path, digest in protocol['source_sha256'].items():
        assert E.sha(path) == digest, ('source changed', path)
    assert E.sha(PLAN) == protocol['plan_sha256']
    assert E.sha(C.CLEAN/'protocol.json') == protocol['clean_protocol_sha256']
    assert E.sha(C.CLEAN/'group_sensitivity/protocol.json') == protocol['shared_group_protocol_sha256']


def _cohort(dataset, seed, eps):
    return f'{dataset}_s{seed}_eps{eps:g}'


def _name(arm, group):
    return f'{arm}_g{group}'


def _config(arm, group, period):
    original, client_class = E.S.config_for(arm, period)
    assert original.groups == 2 and group in (2,) + GROUPS
    config = replace(original, group_count=group)
    assert config.groups == group
    assert {k: v for k, v in asdict(config).items() if k != 'group_count'} == {
        k: v for k, v in asdict(original).items() if k != 'group_count'}
    return config, client_class


def register():
    assert not ROOT.exists() and PLAN.is_file()
    clean = E.read(C.CLEAN/'protocol.json')
    for path, digest in clean['source_sha256'].items():
        assert E.sha(path) == digest, ('frozen clean source changed', path)
    shared = E.read(C.CLEAN/'group_sensitivity/protocol.json')
    for path, digest in shared['source_sha256'].items():
        assert E.sha(path) == digest, ('frozen shared source changed', path)
    assert E.read(C.CLEAN/'final_analysis/analysis_summary.json')['verified_identities'] == 1620
    assert E.read(C.CLEAN/'group_sensitivity/analysis/analysis_summary.json')['verified_identities'] == 270
    sources = dict(shared['source_sha256'])
    sources['scripts/journal_integrated_analysis.py'] = E.sha('scripts/journal_integrated_analysis.py')
    sources['scripts/journal_reviewer_g_comparators_20261210.py'] = E.sha(__file__)
    p = {'registered_date': '2026-12-10', 'datasets': clean['datasets'],
         'epsilons': clean['epsilons'], 'seeds': clean['seeds'], 'arms': list(ARMS),
         'groups': list(GROUPS), 'reference_group': 2, 'period': clean['period'],
         'expected_new_identities': 540, 'new_sanitizations': 0,
         'source_sha256': sources, 'plan_sha256': E.sha(PLAN),
         'clean_protocol_sha256': E.sha(C.CLEAN/'protocol.json'),
         'shared_group_protocol_sha256': E.sha(C.CLEAN/'group_sensitivity/protocol.json'),
         'primary_family': '36 G-interaction AUC contrasts, two-sided paired t and Wilcoxon, global Holm',
         'secondary_family': '36 within-G AUC contrasts, separately corrected',
         'no_outcome_based_group_choice': True}
    assert len(p['datasets'])*len(p['epsilons'])*len(p['seeds'])*len(ARMS)*len(GROUPS) == 540
    ROOT.mkdir(parents=True)
    E.write(ROOT/'protocol.json', p)
    for path in sources:
        dest = ROOT/'used_sources'/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    dest = ROOT/'used_sources'/PLAN
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PLAN, dest)
    print('Registered 540 new comparator identities; G=2 and shared alternatives remain frozen.', flush=True)


def _prepare(data, dataset, seed, eps, folder, args):
    boot, cal, streams, ledger, _, _ = E.B.prepare(data, args, eps if eps > 0 else None, seed, folder)
    streams = C.filter_streams(dataset, data, streams)
    streams, probes, thresholds, ends, audit = E.S.probes_and_streams(data, streams)
    return boot, cal, streams, ledger, probes, thresholds, ends, audit


def _execute(boot, cal, streams, probes, thresholds, ends, config, client_class, seed, data):
    observer = E.S.RetentionObserver(probes, thresholds, ends)
    set_seed(seed)
    started = time.perf_counter()
    loop = E.S.instrumented_loop(boot, cal, streams, config, seed, observer, client_class)
    metrics, scores = E.B.evaluate(loop, data, {}, {})
    retention = E.retention_metrics(observer, data)
    assert all(torch.isfinite(x['scores']).all() for x in loop['local_query_outputs'])
    assert all(torch.isfinite(x['scores']).all() for x in observer.rows)
    return loop, observer, metrics, scores, retention, time.perf_counter()-started


def pilot():
    device = get_device()
    p = E.read(ROOT/'protocol.json'); _sources(p)
    out = ROOT/'pilot'; out.mkdir(exist_ok=False)
    matches, alternatives = [], []
    try:
        args = E.bargs(False)
        for dataset in p['datasets']:
            data = E.B.load_data(Path('data/cache')/dataset/'resnet18', args, device)
            name = _cohort(dataset, 0, 8.)
            folder = out/name
            boot, cal, streams, ledger, probes, thresholds, ends, audit = _prepare(data, dataset, 0, 8., folder, args)
            ref = C.CLEAN/'primary'/name
            assert E.sha(folder/'protected_moments.pt') == E.sha(ref/'protected_moments.pt')
            equal(audit, torch.load(ref/'probe_partition.pt', map_location='cpu', weights_only=False))
            for arm in ARMS:
                for g in (2,) + GROUPS:
                    config, client_class = _config(arm, g, p['period'])
                    loop, observer, metrics, scores, retention, elapsed = _execute(
                        boot, cal, streams, probes, thresholds, ends, config, client_class, 0, data)
                    if g == 2:
                        assert asdict(config) == E.read(ref/(arm+'.json'))['config']
                        E.verify_old(loop, ref, arm)
                        saved = torch.load(ref/(arm+'_probe_scores_and_states.pt'), map_location='cpu', weights_only=False)
                        equal({'probe_scores': observer.rows, 'checkpoint_states': observer.states}, saved)
                        equal(metrics, E.read(ref/(arm+'.json'))['metrics_public_benchmark_not_dp'])
                        equal(retention, E.read(ref/(arm+'.json'))['retention'])
                        matches.append([dataset, arm])
                    else:
                        alternatives.append([dataset, arm, g, elapsed])
            del data
        assert len(matches) == 4 and len(alternatives) == 12
        E.write(out/'verification.json', {'state': 'passed', 'exact_g2_references': matches,
            'finite_alternatives': alternatives, 'source_sha256': E.sha(__file__),
            'new_sanitizations': 0, 'no_performance_selection': True})
        print('Comparator pilot passed: four exact G2 references and twelve finite alternatives.', flush=True)
    except BaseException:
        E.write(out/'failure.json', {'state': 'failed', 'error': traceback.format_exc(),
                                    'exact_g2_references': matches, 'finite_alternatives': alternatives})
        raise


def run():
    device = get_device()
    p = E.read(ROOT/'protocol.json'); _sources(p)
    assert E.read(ROOT/'pilot/verification.json')['state'] == 'passed'
    out = ROOT/'runs'; out.mkdir(exist_ok=False)
    completed = []
    E.write(out/'status.json', {'state': 'starting', 'completed': completed})
    try:
        args = E.bargs(False)
        for dataset in p['datasets']:
            data = E.B.load_data(Path('data/cache')/dataset/'resnet18', args, device)
            for seed in p['seeds']:
                for eps in p['epsilons']:
                    name = _cohort(dataset, seed, eps)
                    folder = out/name
                    boot, cal, streams, ledger, probes, thresholds, ends, audit = _prepare(
                        data, dataset, seed, eps, folder, args)
                    torch.save(audit, folder/'probe_partition.pt')
                    ref = C.CLEAN/'primary'/name
                    assert E.sha(folder/'protected_moments.pt') == E.sha(ref/'protected_moments.pt')
                    assert E.sha(folder/'probe_partition.pt') == E.sha(ref/'probe_partition.pt')
                    for arm in ARMS:
                        for g in GROUPS:
                            identity = [dataset, seed, eps, arm, g]
                            E.write(out/'status.json', {'state': 'running', 'current': identity,
                                                        'completed': completed})
                            config, client_class = _config(arm, g, p['period'])
                            loop, observer, metrics, scores, retention, elapsed = _execute(
                                boot, cal, streams, probes, thresholds, ends, config, client_class, seed, data)
                            label = _name(arm, g)
                            record = {'dataset': dataset, 'seed': seed, 'epsilon_setting': eps,
                                      'method': arm, 'group_count': g, 'config': asdict(config),
                                      'privacy': ledger, 'metrics_public_benchmark_not_dp': metrics,
                                      'retention': retention, 'mechanisms': loop['summary'],
                                      'candidate_download_bytes': (g-1)*config.dim*2*4*loop['summary']['windows'],
                                      'probe_partition_sha256': E.sha(folder/'probe_partition.pt'),
                                      'cached_loop_and_probe_seconds': elapsed}
                            E.write(folder/(label+'.json'), record)
                            for key in ('protected_client_trace', 'protected_server_trace', 'protected_alert_trace'):
                                E.write(folder/(label+'_'+key+'.json'), loop[key])
                            torch.save(scores, folder/(label+'_public_benchmark_scores.pt'))
                            torch.save({'probe_scores': observer.rows, 'checkpoint_states': observer.states},
                                       folder/(label+'_probe_scores_and_states.pt'))
                            completed.append(identity)
                            E.write(out/'status.json', {'state': 'running', 'completed': completed})
                            print(f'REVIEWER G {len(completed)}/540 {identity}', flush=True)
            del data
        assert len(completed) == 540
        E.write(out/'status.json', {'state': 'complete', 'completed': completed, 'new_sanitizations': 0})
    except BaseException:
        E.write(out/'status.json', {'state': 'failed', 'completed': completed,
                                    'error': traceback.format_exc()})
        raise


def _values(record, anchor):
    m = record['mechanisms']
    candidate = (record['group_count']-1)*record['config']['dim']*2*4*m['windows']
    return {'auc': record['metrics_public_benchmark_not_dp']['auc'],
            'normal_fpr_increase': record['retention']['summary']['normal_fpr_increase'],
            'anchored_normal_forgetting': anchor['anchored_normal_forgetting'],
            'updates': m['updates'], 'memory_growth': m['online_prototype_growth_events'],
            'stream_packets': m['stream_upload_packets'],
            'application_bytes': m['initialization_payload_bytes']+m['stream_upload_payload_bytes']+
                m['stream_download_model_bytes']+m['protected_alert_payload_bytes']+candidate,
            'candidate_download_bytes': candidate}


def analyze():
    get_device()
    p = E.read(ROOT/'protocol.json'); _sources(p)
    status = E.read(ROOT/'runs/status.json')
    expected = {(d, s, e, arm, g) for d in p['datasets'] for s in p['seeds']
                for e in p['epsilons'] for arm in ARMS for g in GROUPS}
    assert status['state'] == 'complete' and len(status['completed']) == 540
    assert set(map(tuple, status['completed'])) == expected
    assert E.read(C.CLEAN/'final_analysis/analysis_summary.json')['verified_identities'] == 1620
    assert E.read(C.CLEAN/'group_sensitivity/analysis/analysis_summary.json')['verified_identities'] == 270
    anchors = E.read(C.CLEAN/'final_analysis/ANCHORED_RETENTION_MATRICES.json')
    shared_anchors = E.read(C.CLEAN/'group_sensitivity/analysis/ANCHORED_RETENTION_MATRICES.json')
    values, hashes = {}, {}
    for dataset in p['datasets']:
        labels = torch.load(Path('data/cache')/dataset/'resnet18/test_labels.pt',
                            map_location='cpu', weights_only=False)
        for seed in p['seeds']:
            for eps in p['epsilons']:
                name = _cohort(dataset, seed, eps)
                ref = C.CLEAN/'primary'/name
                shared = C.CLEAN/'group_sensitivity/runs'/name
                folder = ROOT/'runs'/name
                for item in ('protected_moments.pt', 'probe_partition.pt'):
                    assert E.sha(folder/item) == E.sha(ref/item)
                    assert E.sha(folder/item) == E.sha(shared/item)
                assert E.read(folder/'privacy_ledger.json') == E.read(ref/'privacy_ledger.json')
                for arm in ('shared_async',) + ARMS:
                    record = E.read(ref/(arm+'.json'))
                    assert record['config']['group_count'] == 2
                    assert E.sha(ref/(arm+'_probe_scores_and_states.pt'))
                    values[dataset, seed, eps, arm, 2] = _values(
                        {**record, 'group_count': 2}, anchors[f'{dataset}/{seed}/{eps:g}/{arm}'])
                    hashes[str(ref/(arm+'.json'))] = E.sha(ref/(arm+'.json'))
                for g in GROUPS:
                    old = E.read(shared/(f'groups{g}.json'))
                    assert old['group_count'] == g and old['config']['method'] == 'shared_async'
                    values[dataset, seed, eps, 'shared_async', g] = _values(
                        old, shared_anchors[f'{dataset}/{seed}/{eps:g}/{g}'])
                    hashes[str(shared/(f'groups{g}.json'))] = E.sha(shared/(f'groups{g}.json'))
                    for arm in ARMS:
                        label = _name(arm, g)
                        path = folder/(label+'.json')
                        record = E.read(path)
                        assert (record['dataset'], record['seed'], record['epsilon_setting'],
                                record['method'], record['group_count']) == (dataset, seed, eps, arm, g)
                        assert record['probe_partition_sha256'] == E.sha(folder/'probe_partition.pt')
                        assert record['privacy']['protected_moment_cache_sha256'] == E.read(
                            ref/(arm+'.json'))['privacy']['protected_moment_cache_sha256']
                        config, _ = _config(arm, g, p['period'])
                        assert record['config'] == asdict(config)
                        for suffix in ('protected_client_trace.json', 'protected_server_trace.json',
                                       'protected_alert_trace.json', 'public_benchmark_scores.pt',
                                       'probe_scores_and_states.pt'):
                            artifact = folder/(label+'_'+suffix)
                            assert artifact.is_file()
                            hashes[str(artifact)] = E.sha(artifact)
                        client = E.read(folder/(label+'_protected_client_trace.json'))
                        server = E.read(folder/(label+'_protected_server_trace.json'))
                        assert len(client) == record['mechanisms']['windows']
                        assert sum(x['did_update'] for x in client) == record['mechanisms']['updates']
                        assert len(server) == record['mechanisms']['stream_upload_packets']
                        blob = torch.load(folder/(label+'_probe_scores_and_states.pt'),
                                          map_location='cpu', weights_only=False)
                        anchor = A.anchored(blob['probe_scores'], labels)
                        values[dataset, seed, eps, arm, g] = _values(record, anchor)
                        hashes[str(path)] = E.sha(path)
    primary, secondary, tables = [], [], {}
    for dataset in p['datasets']:
        for eps in p['epsilons']:
            for g in (2,) + GROUPS:
                for arm in ('shared_async',) + ARMS:
                    key = f'{dataset}/eps{eps:g}/{arm}/G{g}'
                    tables[key] = {}
                    for endpoint in ('auc', 'normal_fpr_increase', 'anchored_normal_forgetting',
                                     'updates', 'memory_growth', 'stream_packets',
                                     'application_bytes', 'candidate_download_bytes'):
                        seq = [values[dataset, seed, eps, arm, g][endpoint] for seed in p['seeds']]
                        tables[key][endpoint] = estimate(seq) if all(x is not None for x in seq) else None
            for g in GROUPS:
                for arm in ARMS:
                    shared_g = [values[dataset, seed, eps, 'shared_async', g]['auc'] for seed in p['seeds']]
                    other_g = [values[dataset, seed, eps, arm, g]['auc'] for seed in p['seeds']]
                    shared_2 = [values[dataset, seed, eps, 'shared_async', 2]['auc'] for seed in p['seeds']]
                    other_2 = [values[dataset, seed, eps, arm, 2]['auc'] for seed in p['seeds']]
                    metadata = {'group_count': g, 'comparator': arm, 'endpoint': 'prequential_auc'}
                    if any(x is None for x in shared_g+other_g+shared_2+other_2):
                        row = {'name': f'interaction_G{g}_vs_G2_shared_minus_{arm}', 'dataset': dataset,
                               'epsilon_setting': eps, 'difference': None, 't_p_two_sided': None,
                               'wilcoxon_p_two_sided': None, 'reason': 'undefined complete-cohort AUC'}
                        within = dict(row, name=f'within_G{g}_shared_minus_{arm}')
                    else:
                        dg = np.asarray(shared_g)-np.asarray(other_g)
                        d2 = np.asarray(shared_2)-np.asarray(other_2)
                        row = contrast(f'interaction_G{g}_vs_G2_shared_minus_{arm}', dg, d2, dataset, eps)
                        within = contrast(f'within_G{g}_shared_minus_{arm}', shared_g, other_g, dataset, eps)
                    primary.append({**row, **metadata})
                    secondary.append({**within, **metadata})
    assert len(primary) == len(secondary) == 36
    holm(primary); holm(secondary)
    out = ROOT/'analysis'; out.mkdir(exist_ok=False)
    E.write(out/'analysis_summary.json', {'state': 'complete', 'verified_new_identities': 540,
        'reused_shared_alternatives': 270, 'reused_g2_references_per_arm': 90,
        'primary_interactions': primary, 'secondary_within_g': secondary,
        'descriptive_tables': tables, 'result_hashes': hashes,
        'protocol_sha256': E.sha(ROOT/'protocol.json'), 'new_sanitizations': 0,
        'no_group_selection_from_outcomes': True,
        'scope': 'assessment-driven known-benchmark matched G sensitivity; not new cameras'})
    print('Complete 540-case matched G comparator analysis, 36+36 fixed families.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('register', 'pilot', 'run', 'analyze'))
    globals()[parser.parse_args().action]()
