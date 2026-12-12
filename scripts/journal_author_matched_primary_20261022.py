"""Separate primary-stage driver; smoke gate required before development/final.

Does not run multiple stages automatically. Execute only in the trusted GPU
workspace under the corresponding pre-outcome registration.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import time
import traceback

import torch

from scripts import journal_author_matched_features_20261022 as C

ROOT = C.BASE / 'primary_v1'
DOC = Path('docs/journal_revision_20261019/comparison_claim_audit_20261022/MATCHED_FEATURE_PRIMARY_REGISTRATION_20261022.md')
EXPECTED_CORE = '76a7a1de2f4080ca7d942d841deab26d15765909663bae6d982f2fba10ddfbda'
CONFIGS = [(0, 0)] + [(a, b) for a in range(1, 6) for b in [20, 200]]
RATES = [.001, .01, .1]


class Observer:
    """Observational, synchronized timings outside algorithm state and RNGs."""
    def __init__(self):
        self.rows, self.old = {}, []

    def wrap(self, owner, name, label):
        original = getattr(owner, name)
        def call(*args, **kwargs):
            torch.cuda.synchronize(); start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                torch.cuda.synchronize()
                row = self.rows.setdefault(label, {'calls': 0, 'seconds': 0.})
                row['calls'] += 1; row['seconds'] += time.perf_counter()-start
        self.old.append((owner, name, original)); setattr(owner, name, call)

    def __enter__(self):
        self.wrap(C.ExampleMemory, 'update', 'example_admission_including_BI_if_enabled')
        self.wrap(C.PrototypeMemory, 'update', 'prototype_admission')
        self.wrap(C.DriftSentinel, 'update', 'detector')
        self.wrap(torch.optim.SGD, 'step', 'optimizer_step_only')
        self.wrap(C.Engine, 'aggregate', 'server_opportunity_including_download')
        self.wrap(PrimaryEngine, 'evaluate', 'evaluation')
        self.wrap(C.Engine, 'step', 'inclusive_stream_tick')
        return self

    def __exit__(self, *exc):
        for owner, name, old in reversed(self.old):
            setattr(owner, name, old)


class PrimaryEngine(C.Engine):
    def __init__(self, data, arm, budget, seed, lr, split, pilot=False):
        assert split in ['validation', 'test']
        self.split = split
        super().__init__(data, arm, budget, seed, lr, pilot)

    def evaluate(self):
        if self.split == 'validation':
            return super().evaluate()
        before = C.model_hash(self.server); training = self.server.training
        self.server.eval(); rows = self.data.membership['test']
        correct = torch.zeros(10, dtype=torch.long, device='cuda'); count = torch.zeros_like(correct)
        with torch.no_grad():
            for start in range(0, len(rows), 4096):
                rr = rows[start:start+4096].to('cuda'); y = self.data.y[rr]
                good = self.server(self.data.x[rr]).argmax(1) == y
                correct += torch.bincount(y[good], minlength=10); count += torch.bincount(y, minlength=10)
        self.server.train(training)
        assert before == C.model_hash(self.server)
        return {'correct_by_class': correct.cpu().tolist(), 'count_by_class': count.cpu().tolist()}


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(v) for v in value)
    return 0


def resources(engine, observer, seconds):
    parameter_bytes = sum(p.numel()*p.element_size() for p in engine.server.parameters())
    memory = []
    for m in engine.memories:
        if m is None:
            memory.append({'tensor_payload_bytes': 0, 'audit_ids_bytes': 0, 'rows': 0})
        elif isinstance(m, C.ExampleMemory):
            memory.append({'tensor_payload_bytes': tensor_bytes([m.x, m.y, m.t]),
                           'audit_ids_bytes': tensor_bytes(m.ids), 'rows': len(m.x),
                           'peak_candidate_rows': m.peak_candidates})
        else:
            memory.append({'tensor_payload_bytes': tensor_bytes([m.P, m.label, m.count]),
                           'audit_ids_bytes': 0, 'rows': len(m)})
    for row in memory:
        assert row['tensor_payload_bytes'] <= engine.budget * (4*engine.data.d+12)
    return {'wall_seconds_including_synchronized_instrumentation': seconds,
            'timed_scopes': observer.rows, 'timing_scopes_overlap_do_not_sum': True,
            'learner_scope': 'optimizer-step timing excludes forward/backward; inclusive tick includes fitting and bookkeeping',
            'model_parameter_bytes': parameter_bytes,
            'uploads': engine.uploads, 'downloads': engine.downloads,
            'upload_application_bytes': engine.uploads*parameter_bytes,
            'download_application_bytes': engine.downloads*parameter_bytes,
            'persistent_model_tensor_bytes': parameter_bytes*9,
            'optimizer_tensor_bytes': sum(tensor_bytes(o.state_dict()) for o in engine.optimizers),
            'detector_reference_tensor_bytes': sum(tensor_bytes(d.reference) for d in engine.detectors),
            'detector_history_entries': sum(len(d.d_hist)+len(d._raw_hist) for d in engine.detectors),
            'generator_state_bytes': sum(tensor_bytes(g.get_state()) for g in engine.generators),
            'memory': memory, 'current_stream_rows': len(engine.processed), 'optimizer_updates': engine.updates,
            'cuda_peak_allocated_process_bytes_including_full_feature_cache': torch.cuda.max_memory_allocated(),
            'scope_limits': ['cached features; encoder excluded', 'same GPU may host unrelated workloads',
                             'application parameter payload; physical transport and scalar wire serialization excluded',
                             'Python object/trace/checkpoint/dataset storage not equalized by replay ceiling',
                             'detector objects are allocated in all arms for software uniformity; only A5 updates them',
                             'not an energy measurement or deployment throughput benchmark']}


def metrics(engine):
    acc = []
    for rec in engine.stages:
        correct, count = rec['correct_by_class'], rec['count_by_class']
        assert all(n > 0 for n in count)
        acc.append([a/b for a, b in zip(correct, count)])
    tasks = engine.tasks
    task_matrix = [[sum(engine.stages[s]['correct_by_class'][c] for c in classes)/
                    sum(engine.stages[s]['count_by_class'][c] for c in classes)
                    for classes in tasks] for s in range(5)]
    final = engine.stages[-1]
    seen_stage = []
    for s in range(5):
        classes = [c for task in tasks[:s+1] for c in task]
        seen_stage.append(sum(engine.stages[s]['correct_by_class'][c] for c in classes)/
                          sum(engine.stages[s]['count_by_class'][c] for c in classes))
    return {'final_all_frame_accuracy': sum(final['correct_by_class'])/sum(final['count_by_class']),
            'final_macro_category_accuracy': sum(acc[-1])/10,
            'mean_stage_seen_accuracy': sum(seen_stage)/5,
            'mean_historical_forgetting': sum(max(task_matrix[s][t] for s in range(t, 5))-task_matrix[-1][t]
                                            for t in range(4))/4,
            'task_matrix': task_matrix, 'class_matrix': acc, 'stage_seen_accuracy': seen_stage,
            'task_categories': tasks, 'split': engine.split, 'stage_count_matrices': engine.stages}


def source_gate():
    assert C.sha(Path(C.__file__)) == EXPECTED_CORE
    receipt = json.loads((C.BASE/'software_pilot_v1/SOFTWARE_VERIFICATION.json').read_text())
    assert receipt['state'] == 'PASSED' and len(receipt['cases']) == 11
    for p, h in receipt['source_sha256'].items():
        assert C.sha(p) == h, p
    return {**receipt['source_sha256'], str(Path(__file__)): C.sha(__file__), str(DOC): C.sha(DOC)}


def smoke(data, hashes):
    root = ROOT/'driver_smoke_v1'; root.mkdir(parents=True, exist_ok=False)
    C.atomic_json(root/'REGISTRATION.json', {'source_sha256': hashes, 'seed': 10000, 'scope': 'development-prefix instrumentation parity'})
    rows=[]
    try:
        for arm, budget in CONFIGS:
            old = C.Engine(data, arm, budget, 10000); expected=old.run(); del old
            engine = PrimaryEngine(data, arm, budget, 10000, .01, 'validation', pilot=True)
            with Observer() as observer:
                start=time.perf_counter(); actual=engine.run(); elapsed=time.perf_counter()-start
            C.assert_tree_equal(expected, actual)
            rec={'arm':arm,'budget':budget,'state':'PASSED','exact_core_state':True,
                 'resource': resources(engine, observer, elapsed)}
            assert observer.rows['optimizer_step_only']['calls'] == engine.updates
            rows.append(rec); del engine, expected, actual
        assert source_gate()==hashes
        C.atomic_json(root/'DRIVER_VERIFICATION.json', {'state':'PASSED','cases':rows,'source_sha256':hashes,
                                                       'test_evaluated':False,'primary_training_launched':False})
        C.atomic_json(root/'status.json', {'state':'PASSED','completed':len(rows)})
    except Exception:
        C.atomic_json(root/'status.json', {'state':'FAILED','traceback':traceback.format_exc()})
        raise


def run_stage(data, stage, hashes):
    smoke_receipt=json.loads((ROOT/'driver_smoke_v1/DRIVER_VERIFICATION.json').read_text())
    assert smoke_receipt['state']=='PASSED' and smoke_receipt['source_sha256']==hashes
    root=ROOT/stage; root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        registration={'stage':stage,'source_sha256':hashes,'input_manifest_sha256':C.EXPECTED_INPUT,
                      'seeds':[10000,10001,10002] if stage=='development' else list(range(15)),
                      'rates':RATES if stage=='development' else None,'configs':[list(x) for x in CONFIGS]}
        selection=None
        if stage=='final':
            selection=json.loads((ROOT/'development/SELECTED_RATES.json').read_text())
            assert selection['state']=='PASSED' and selection['source_sha256']==hashes
            registration['selection_sha256']=C.sha(ROOT/'development/SELECTED_RATES.json')
        reg=root/'REGISTRATION.json'
        if reg.exists():
            assert json.loads(reg.read_text())==registration
        else:
            C.atomic_json(reg, registration)
        results=[]
        for arm,budget in CONFIGS:
            for rate in RATES if stage=='development' else [selection['rates'][f'A{arm}_B{budget}']]:
                for seed in registration['seeds']:
                    identity=f'A{arm}_B{budget}_lr{rate:g}_s{seed}'; path=root/(identity+'.json')
                    if path.exists():
                        previous=json.loads(path.read_text())
                        assert all(previous[k]==v for k,v in [('identity',identity),('arm',arm),('budget',budget),('lr',rate),('seed',seed)])
                        if previous['state']=='PASSED':
                            assert C.sha(root/(identity+'.pt'))==previous['checkpoint_sha256']
                        results.append(previous); continue
                    case={'identity':identity,'arm':arm,'budget':budget,'lr':rate,'seed':seed,'state':'RUNNING'}
                    C.atomic_json(path,case)
                    try:
                        engine=PrimaryEngine(data,arm,budget,seed,rate,'validation' if stage=='development' else 'test')
                        torch.cuda.reset_peak_memory_stats()
                        with Observer() as observer:
                            start=time.perf_counter(); state=engine.run(); elapsed=time.perf_counter()-start
                        torch.save(state,root/(identity+'.pt'))
                        case.update(state='PASSED',metrics=metrics(engine),initial_model_sha256=engine.initial_hash,
                                    resources=resources(engine,observer,elapsed),checkpoint_sha256=C.sha(root/(identity+'.pt')))
                        del engine,state
                    except Exception:
                        case.update(state='FAILED',traceback=traceback.format_exc())
                    C.atomic_json(path,case); results.append(case)
                    C.atomic_json(root/'status.json',{'state':'RUNNING','completed':len(results),'failures':sum(r['state']!='PASSED' for r in results)})
                    print(json.dumps({k:case[k] for k in ['identity','state']}),flush=True)
        expected=99 if stage=='development' else 165
        assert len(results)==expected
        assert source_gate()==hashes
        if stage=='development':
            rates={}; candidates={}
            for arm,budget in CONFIGS:
                scores=[]
                for rate in RATES:
                    cohort=[r for r in results if r['arm']==arm and r['budget']==budget and r['lr']==rate]
                    assert len(cohort)==3
                    finite=all(r['state']=='PASSED' for r in cohort)
                    score=sum(r['metrics']['final_all_frame_accuracy'] for r in cohort)/3 if finite else None
                    scores.append({'rate':rate,'eligible':finite,'mean_final_validation_accuracy':score})
                eligible=[r for r in scores if r['eligible']]
                candidates[f'A{arm}_B{budget}']=scores
                if eligible:
                    rates[f'A{arm}_B{budget}']=max(eligible,key=lambda r:(r['mean_final_validation_accuracy'],-r['rate']))['rate']
            selection_state='PASSED' if len(rates)==len(CONFIGS) else 'FAILED'
            C.atomic_json(root/'SELECTED_RATES.json',{'state':selection_state,'rates':rates,'candidates':candidates,'source_sha256':hashes})
        C.atomic_json(root/'status.json',{'state':'COMPLETE','completed':len(results),'expected':expected,
                      'failures':sum(r['state']!='PASSED' for r in results),
                      'final_inference_permitted':stage=='final' and all(r['state']=='PASSED' for r in results)})


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','development','final']);args=p.parse_args()
    hashes=source_gate();data=C.Data()
    if args.stage=='smoke':smoke(data,hashes)
    else:run_stage(data,args.stage,hashes)


if __name__=='__main__':
    main()
