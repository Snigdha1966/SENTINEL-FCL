"""Assessment-driven evaluation extension; measured October 20 sources stay frozen.

Only the new observer sees raw held-out queries. It never feeds observations,
labels, clocks or random values into the protected loop. Dynamic instrumentation
copies the exact frozen function into a separate namespace; no monkeypatch of P.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import math

import numpy as np
import torch

from sentinel.critical_revision import pipeline as P
from scripts.journal_surveillance_followup import FollowupClient


@dataclass(frozen=True)
class SeniorConfig(P.LoopConfig):
    learning_clock: str = 'drift'
    memory_clock: str = 'drift'
    period: int = 20
    score_kind: str = 'combined'
    detector_fault: str = 'none'
    group_count: int = 2
    initial_slots: int = 8

    @property
    def groups(self):
        return self.group_count if self.method in {'sync_gated','async_clustered','shared_async'} else 1


class ClockClient(P.ProtectedClient):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs); self.block_count=0

    def observe(self,value):
        if self.config.learning_clock == self.config.memory_clock == 'drift':
            return super().observe(value)
        self.block_count+=1
        self.recent.append(value.mean)
        reading=self.detector.update(torch.stack(list(self.recent)))
        self.events+=int(reading.is_drift)
        with torch.no_grad():
            cm=torch.stack([v.mean for v in self.calibration]); cq=torch.stack([v.second for v in self.calibration])
            threshold=float(self.model.expected_nll(cm,cq).quantile(self.config.quarantine_quantile))
            incoming=float(self.model.expected_nll(value.mean,value.second))
        admitted=incoming<=threshold
        periodic=(self.block_count % self.config.period)==0
        learning_event=reading.is_drift if self.config.learning_clock=='drift' else periodic
        memory_event=reading.is_drift if self.config.memory_clock=='drift' else periodic
        fit=admitted and learning_event
        before=len(self.memory.items)
        result={'optimizer_steps':0,'parameter_delta_norm':0.0,'loss':None}
        if fit:
            result=self.model.fit_moments(value,self.active_memory(),self.config.local_steps,
                self.config.learning_rate,anchor=self.model.vector())
            self.updates+=1;self.steps+=result['optimizer_steps']
        # Independent insertion is an explicit alternative. Keep fit-before-insert.
        if admitted and memory_event:self.memory.offer(value,allow_grow=True)
        self.last=value
        row={'block':value.key,'client':self.cid,'d':reading.d,'threshold':reading.threshold,
             'drift_event':reading.is_drift,'normality_threshold':threshold,'protected_expected_nll':incoming,
             'admitted':admitted,'did_update':fit,'memory_offered':bool(admitted and memory_event),
             'learning_event':bool(learning_event),'memory_event':bool(memory_event),
             'prototypes_before':before,'prototypes_after':len(self.memory.items),**result}
        self.trace.append(row);return row


class ScoreClient(P.ProtectedClient):
    @torch.no_grad()
    def score_private_query(self,features):
        if self.config.score_kind=='gaussian':return self.model.expected_nll(features,features.square())
        if self.config.score_kind=='knn':
            means,_=self.active_memory().tensors()
            return torch.cdist(features,means).square().topk(min(5,len(means)),largest=False).values.mean(1)
        return super().score_private_query(features)


def config_for(name,period=20):
    if name in ['drift_periodic','periodic_drift','periodic_periodic']:
        a,b=name.split('_');return SeniorConfig(learning_clock=a,memory_clock=b,period=period),ClockClient
    if name in ['miss_all','miss_alternate','delay4','extra10','adwin_d']:
        return SeniorConfig(detector_fault=name),FollowupClient
    if name in ['frozen_gaussian','frozen_knn']:
        return SeniorConfig(method='frozen',score_kind=name.split('_')[1]),ScoreClient
    return SeniorConfig(method=name),P.ProtectedClient


def instrumented_loop(boot,cal,streams,config,seed,observer=None,client_class=P.ProtectedClient):
    source=inspect.getsource(P.run_loop)
    source=source.replace('def run_loop(bootstrap_clients, calibration_clients, streams, config, seed):',
        'def observed_loop(bootstrap_clients, calibration_clients, streams, config, seed):')
    marker='    def dispatch(cid, index, time):'
    assert source.count(marker)==1
    source=source.replace(marker,"    observer('initial',clients,server,None,None)\n\n"+marker)
    marker='        return None\n\n    if config.method'
    # An observer is called after every dispatch by a wrapper, after all method
    # side effects but before any future receive. No result changes packet logic.
    replacement="        return None\n\n    original_dispatch=dispatch\n    def dispatch(cid,index,time):\n        packet=original_dispatch(cid,index,time)\n        observer('dispatch',clients,server,cid,index)\n        return packet\n\n    if config.method"
    assert source.count(marker)==1;source=source.replace(marker,replacement)
    ns=dict(vars(P));ns.update(ProtectedClient=client_class,observer=observer or (lambda *a:None))
    exec(compile(source,'<frozen-loop-observer-copy>','exec'),ns)
    return ns['observed_loop'](boot,cal,streams,config,seed)


def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def probes_and_streams(data,streams,prune=True):
    """Public-ID split. Labels are not read here; whole blocks remain immutable."""
    video=data['test_video'];train_video=data['train_video']
    train_ids=sorted(train_video.unique().tolist())
    probes={i:[] for i in range(len(streams))};thresholds={i:[] for i in range(len(streams))}
    used_train=set();normal_probe_ids=set()
    for rank,v in enumerate(train_ids):
        cid=rank%len(streams); rows=torch.nonzero(train_video==v,as_tuple=True)[0]
        reserve=[];calibration=[]
        for b,start in enumerate(range(0,len(rows),128)):
            block=rows[start:start+128]
            if b%5==4:reserve.extend(block.tolist())
            else:
                used_train.update(block.tolist())
                if b%5==0:calibration.extend(block.tolist())
        if reserve:
            chosen=np.asarray(reserve)[np.linspace(0,len(reserve)-1,min(64,len(reserve)),dtype=int)]
            ids=torch.tensor(chosen,dtype=torch.long,device=data['train'].device)
            normal_probe_ids.update(chosen.tolist())
            probes[cid].append({'kind':'historical_normal','condition':f'train_{v}','phase':0,
                'rows':ids.cpu(),'features':data['train'][ids]})
        if calibration:
            chosen=np.asarray(calibration)[np.linspace(0,len(calibration)-1,min(64,len(calibration)),dtype=int)]
            ids=torch.tensor(chosen,dtype=torch.long,device=data['train'].device)
            thresholds[cid].append(data['train'][ids])
    assert not used_train.intersection(normal_probe_ids)
    new_streams=[];ends={};phase_map={};test_probe_ids=set();adapt_ids=set()
    for cid,stream in enumerate(streams):
        vids=list(dict.fromkeys(int(video[rows[0]]) for _,_,rows in stream))
        chunks=[list(x) for x in np.array_split(vids,min(4,len(vids)))]
        vphase={int(v):j+1 for j,chunk in enumerate(chunks) for v in chunk};phase_map[cid]=vphase
        new=[];phase_end={};mixed={}
        for value,raw,rows in stream:
            v=int(video[rows[0]]); block=int(value.key.rsplit('_b',1)[1]);phase=vphase[v]
            if prune and block%5==4:
                mixed.setdefault((phase,v),[]).append((rows,raw));test_probe_ids.update(rows.tolist())
                continue
            new.append((value,raw,rows));phase_end[phase]=len(new)-1;adapt_ids.update(rows.tolist())
        for (phase,v),items in mixed.items():
            rows=torch.cat([x[0] for x in items]);features=torch.cat([x[1] for x in items])
            # Preserve all reserved rows for discrimination and video-cluster audit.
            probes[cid].append({'kind':'mixed','condition':f'test_{v}','phase':phase,'rows':rows.cpu(),'features':features})
        if not new:raise ValueError('probe split leaves empty adaptation stream')
        new_streams.append(new);ends[cid]={i:phase for phase,i in phase_end.items()}
    assert not adapt_ids.intersection(test_probe_ids)
    assert len(test_probe_ids)==len(set(test_probe_ids))
    audit={'pruned':prune,'normal_probe_train_ids':sorted(normal_probe_ids),
           'mixed_probe_test_ids':sorted(test_probe_ids),'adapt_test_ids':sorted(adapt_ids),
           'train_probe_fit_overlap':0,'test_probe_adaptation_overlap':0,
           'phase_by_client_video':phase_map,'checkpoint_last_indices':ends,
           'probe_rows':[{k:v for k,v in p.items() if k!='features'} for ps in probes.values() for p in ps]}
    return new_streams,probes,thresholds,ends,audit


class RetentionObserver:
    def __init__(self,probes,threshold_inputs,ends):
        self.probes,self.threshold_inputs,self.ends=probes,threshold_inputs,ends
        self.rows=[];self.thresholds={};self.states=[]

    @torch.no_grad()
    def __call__(self,event,clients,server,cid,index):
        if event=='initial':
            for i,c in enumerate(clients):
                xs=torch.cat(self.threshold_inputs[i])
                scores=c.score_private_query(xs)
                self.thresholds[i]=float(scores.quantile(.99))
                self.evaluate(c,0)
        elif index in self.ends[cid]:self.evaluate(clients[cid],self.ends[cid][index])

    @torch.no_grad()
    def evaluate(self,client,stage):
        cid=client.cid
        before=client.model.vector();local=client.memory.payload()
        def remote_payload():
            if client.remote_memory is None:return None
            if not client.remote_memory.items:return before.new_empty((0,2*client.config.dim))
            return client.remote_memory.payload()
        remote=remote_payload()
        for probe in self.probes[cid]:
            scores=client.score_private_query(probe['features']).detach().cpu()
            self.rows.append({'client':cid,'stage':stage,'threshold':self.thresholds[cid],
                **{k:v for k,v in probe.items() if k!='features'},'scores':scores})
        assert torch.equal(before,client.model.vector()) and torch.equal(local,client.memory.payload())
        after_remote=remote_payload()
        assert (remote is None and after_remote is None) or (remote is not None and after_remote is not None and torch.equal(remote,after_remote))
        self.states.append({'client':cid,'stage':stage,'model':before.cpu(),'local_bank':local.cpu(),
                            'remote_bank':None if remote is None else remote.cpu()})


def assert_parity(a,b):
    assert a['summary']==b['summary']
    for key in ['protected_client_trace','protected_server_trace','protected_alert_trace']:
        assert a[key]==b[key],key
    for key in ['models','protected_server_models','protected_server_banks']:
        assert len(a[key])==len(b[key]);assert all((x is None and y is None) or torch.equal(x,y) for x,y in zip(a[key],b[key]))
    assert len(a['local_query_outputs'])==len(b['local_query_outputs'])
    for x,y in zip(a['local_query_outputs'],b['local_query_outputs']):
        for key in x:
            assert torch.equal(x[key],y[key]) if isinstance(x[key],torch.Tensor) else x[key]==y[key],key
