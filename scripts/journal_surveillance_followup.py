"""Registered causal faults/storage/group sensitivity on immutable CUDA inputs.

Prior core sources are never edited. A scoped single-thread factory substitution
supplies the explicit experimental client; finally restores the original factory.
This is a follow-up on previously inspected test videos, not fresh test selection.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch

from scripts import journal_integrated_benchmark as B
from sentinel.critical_revision import pipeline as P
from sentinel.critical_revision.normality import MomentMemory
from sentinel.utils import get_device, set_seed

ORIGINAL_CLIENT=P.ProtectedClient
VARIANTS=['miss_all','miss_alternate','delay4','extra10','groups1','groups3','groups4',
          'fixed_frozen12','fixed_local_always12','fixed_local_gated12','fixed_shared6','adwin_d']


@dataclass(frozen=True)
class FollowupConfig(P.LoopConfig):
    group_count:int=2
    detector_fault:str='none'
    initial_slots:int=8

    @property
    def groups(self):return self.group_count


class CausalDetector:
    def __init__(self,base,fault):
        self.base,self.fault=base,fault
        self.pending=deque();self.count=0;self.events=0;self.original=None
        if fault=='adwin_d':
            vendor=str(Path('.journal_vendor').resolve())
            if Path(vendor).is_dir() and vendor not in sys.path:sys.path.append(vendor)
            from river import __version__
            from river.drift import ADWIN
            assert __version__=='0.22.0','use the already pinned isolated River package'
            self.adwin=ADWIN(delta=.002,clock=1)

    def update(self,values):
        r=self.base.update(values);self.original=r;self.count+=1
        if self.fault=='delay4':
            self.pending.append(r)
            return self.pending.popleft() if len(self.pending)>4 else replace(r,d=0.,dp_d=0.,is_drift=False)
        if self.fault=='adwin_d':
            self.adwin.update(r.d)
            return replace(r,is_drift=bool(self.adwin.drift_detected))
        if r.is_drift:self.events+=1
        if self.fault=='miss_all' or (self.fault=='miss_alternate' and r.is_drift and self.events%2==1):
            return replace(r,d=0.,dp_d=0.,is_drift=False) if r.is_drift else r
        if self.fault=='extra10' and self.count%10==0:return replace(r,d=1.,dp_d=1.,is_drift=True)
        return r


class FollowupClient(ORIGINAL_CLIENT):
    def __init__(self,cid,bootstrap,calibration,config,seed):
        super().__init__(cid,bootstrap,calibration,config,seed)
        if config.initial_slots!=8:
            if len(bootstrap)<config.initial_slots:raise ValueError('not enough distinct normal blocks to fill registered capacity')
            self.memory=MomentMemory(config.memory_budget)
            for i in np.linspace(0,len(bootstrap)-1,config.initial_slots,dtype=int):self.memory.offer(bootstrap[i])
        self.detector=CausalDetector(self.detector,config.detector_fault)

    def observe(self,value):
        row=super().observe(value)
        original=self.detector.original
        row.update(original_d=original.d,original_drift_event=original.is_drift,detector_fault=self.config.detector_fault)
        return row


@contextmanager
def experimental_client():
    if P.ProtectedClient is not ORIGINAL_CLIENT:raise RuntimeError('parallel/reentrant client substitution forbidden')
    P.ProtectedClient=FollowupClient
    try:yield
    finally:P.ProtectedClient=ORIGINAL_CLIENT


def variant_config(variant):
    if variant.startswith('fixed_'):
        method={'fixed_frozen12':'frozen','fixed_local_always12':'local_always',
                'fixed_local_gated12':'local_gated','fixed_shared6':'shared_async'}[variant]
        budget=6 if method=='shared_async' else 12
        return FollowupConfig(method=method,memory_budget=budget,initial_slots=budget)
    if variant.startswith('groups'):return FollowupConfig(group_count=int(variant[-1]))
    return FollowupConfig(detector_fault=variant)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(boot,cal,streams,config,seed):
    with experimental_client():return P.run_loop(boot,cal,streams,config,seed)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--input',type=Path,default=Path('results/eval/journal_critical_20261020/primary'))
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(15)))
    args=p.parse_args();device=get_device();args.output.mkdir(parents=True,exist_ok=False)
    datasets=['avenue','shanghaitech'];seeds=[9001] if args.pilot else args.seeds
    epsilons=[8.] if args.pilot else [2.,8.,0.]
    sources=[Path(__file__).resolve().relative_to(Path.cwd().resolve()),Path('scripts/journal_integrated_benchmark.py')]+list(Path('sentinel/critical_revision').glob('*.py'))
    sources+=[Path('sentinel/modules/m1_drift_sentinel.py')]
    protocol={'stage':'mechanical development pilot' if args.pilot else 'registered follow-up, previous test outcomes known',
        'datasets':datasets,'seeds':seeds,'epsilons':epsilons,'variants':VARIANTS,'input':str(args.input),
        'configs':{v:asdict(variant_config(v)) for v in VARIANTS},
        'privacy':'EXACT prior primary/development protected caches; zero new raw sanitizations; unchanged frame-record scope',
        'hypotheses':'48 original-shared minus fault/ADWIN/group conditions +18 fixed_shared6 minus fixed frozen/local conditions =66 paired contrasts, one global Holm family per two-sided test type',
        'limits':['causal synthetic controller faults, not natural drift detection accuracy','fixed controls match 12 per-edge moment-vector capacity including downloaded bank; server state/payloads differ',
                  'ADWIN .22 delta .002 clock1 consumes protected MMD d; not the earlier raw-feature ADWIN construction',
                  'no person/video privacy, physical network deployment, optimal tuning or new independent datasets'],
        'source_sha256':{str(s):sha(s) for s in sources}}
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for s in sources:
        target=args.output/'used_sources'/s;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(s,target)
    bargs=argparse.Namespace(dim=16,pilot=args.pilot,pilot_windows=100000,clients=4,block_size=128,delta=1e-6,protected_input_root=args.input)
    completed=[];status=args.output/'status.json'
    try:
        for dataset in datasets:
            data=B.load_data(Path('data/cache')/dataset/'resnet18',bargs,device)
            shutil.copyfile(args.input/(dataset+'_partition.json'),args.output/(dataset+'_partition.json'))
            for seed in seeds:
                for eps in epsilons:
                    folder=args.output/f'{dataset}_s{seed}_eps{eps:g}'
                    boot,cal,streams,ledger,members,controls=B.prepare(data,bargs,eps if eps>0 else None,seed,folder)
                    for variant in VARIANTS:
                        status.write_text(json.dumps({'state':'running','current':[dataset,seed,eps,variant],'completed':completed}))
                        set_seed(seed);cfg=variant_config(variant);begin=time.perf_counter()
                        loop=run(boot,cal,streams,cfg,seed)
                        metrics,scores=B.evaluate(loop,data,members,controls)
                        summary=loop['summary'];vectors=summary['prototype_vectors']+summary['downloaded_prototype_vectors']
                        if variant.startswith('fixed_'):assert vectors==len(boot)*12,(variant,vectors)
                        # Group selection consumes all candidate model vectors; record extra downloads.
                        candidate_bytes=(cfg.groups-1)*cfg.dim*2*4*summary['windows'] if cfg.federated else 0
                        result={'dataset':dataset,'seed':seed,'epsilon_setting':eps,'variant':variant,'config':asdict(cfg),
                            'privacy':ledger,'metrics_public_benchmark_not_dp':metrics,'mechanisms':summary,
                            'candidate_model_download_bytes_correction':candidate_bytes,
                            'edge_moment_vectors':vectors,'edge_moment_vector_bytes':vectors*2*cfg.dim*4,
                            'server_moment_vector_bytes':summary['server_prototype_vectors']*2*cfg.dim*4,
                            'cached_pipeline_and_evaluation_seconds':time.perf_counter()-begin}
                        (folder/(variant+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
                        for key in ['protected_client_trace','protected_server_trace','protected_alert_trace']:
                            (folder/(variant+'_'+key+'.json')).write_text(json.dumps(loop[key],allow_nan=False))
                        torch.save(scores,folder/(variant+'_public_benchmark_scores.pt'))
                        torch.save({'models':loop['models'],'server_models':loop['protected_server_models'],'server_banks':loop['protected_server_banks']},folder/(variant+'_protected_state.pt'))
                        completed.append([dataset,seed,eps,variant])
                        print(json.dumps({'completed':completed[-1],'auc':metrics['auc'],'updates':summary['updates']}),flush=True)
            del data
        status.write_text(json.dumps({'state':'complete','completed':completed,'new_sanitizations':0}))
    except BaseException:
        status.write_text(json.dumps({'state':'failed','completed':completed,'error':traceback.format_exc()}));raise


if __name__=='__main__':main()
