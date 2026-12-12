from dataclasses import replace
import pytest
import torch

from scripts.journal_surveillance_followup import (CausalDetector, FollowupConfig,
    ORIGINAL_CLIENT, experimental_client, run, variant_config)
from sentinel.critical_revision import pipeline as P
from sentinel.critical_revision.privacy import ProtectedMoments
from sentinel.modules.m1_drift_sentinel import DriftReading
from sentinel.utils import get_device


class Readings:
    def update(self,x):
        event=bool(x)
        return DriftReading(float(event),event,.5,float(event),float(event))


def test_delayed_alarm_is_causal_and_shifted_exactly_four_calls():
    get_device();d=CausalDetector(Readings(),'delay4')
    observed=[d.update(x).is_drift for x in [1,0,0,0,0,0]]
    assert observed==[False,False,False,False,True,False]


def test_alarm_miss_and_false_alarm_interventions_have_registered_effect():
    get_device();d=CausalDetector(Readings(),'miss_alternate')
    r=[d.update(x) for x in [1,0,1,1]]
    assert [v.is_drift for v in r]==[False,False,True,False]
    assert [v.d for v in r]==[0.,0.,1.,0.]
    d=CausalDetector(Readings(),'extra10')
    r=[d.update(0) for _ in range(20)]
    assert [i+1 for i,v in enumerate(r) if v.is_drift]==[10,20]


def test_factory_restores_original_even_on_exception():
    get_device()
    with pytest.raises(RuntimeError):
        with experimental_client():
            assert P.ProtectedClient is not ORIGINAL_CLIENT
            raise RuntimeError('intentional fixture exception')
    assert P.ProtectedClient is ORIGINAL_CLIENT


def test_no_intervention_matches_original_and_fixed_storage_is_full():
    device=get_device()
    boot=[[ProtectedMoments(f'{c}_{i}',torch.full((16,),i*.00001,device=device),torch.full((16,),.03,device=device)) for i in range(50)] for c in range(4)]
    cal=[b[:5] for b in boot]
    streams=[[(b[i],torch.zeros(2,16,device=device),torch.tensor([2*i,2*i+1])) for i in range(8)] for b in boot]
    old=P.run_loop(boot,cal,streams,P.LoopConfig(),0)
    new=run(boot,cal,streams,FollowupConfig(),0)
    assert old['summary']==new['summary']
    for a,b in zip(old['local_query_outputs'],new['local_query_outputs']):assert torch.equal(a['scores'],b['scores'])
    for a,b in zip(old['protected_server_models'],new['protected_server_models']):assert torch.equal(a,b)
    for variant in ['fixed_frozen12','fixed_local_gated12','fixed_shared6']:
        out=run(boot,cal,streams,variant_config(variant),0)['summary']
        assert out['prototype_vectors']+out['downloaded_prototype_vectors']==48
