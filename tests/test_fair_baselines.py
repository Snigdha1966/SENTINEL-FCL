"""Numerical contracts for the reviewer follow-up, canonical execution on CUDA."""
import torch
import torch.nn.functional as F

from scripts.journal_fair_baselines import METHODS, grids, SeenLwF, storage_bytes
from sentinel.utils import get_device


def test_every_method_has_sixteen_unique_registered_candidates():
    for name in METHODS:
        candidates=grids(name)
        assert len(candidates)==16
        assert len({tuple(sorted(c.items())) for c in candidates})==16
        assert {c['lr'] for c in candidates}=={.0005,.005}
        assert {c['momentum'] for c in candidates}=={0.,.9}


def test_lwf_ignores_unseen_outputs_and_matches_seen_output_kl():
    device=get_device()
    model=torch.nn.Linear(3,4).to(device)
    x=torch.tensor([[1.,2.,3.],[-1.,.5,.3]],device=device)
    y=torch.tensor([0,1],device=device)
    method=SeenLwF(.7,device)
    method.on_experience_end(model,torch.tensor([0,1]),x,y)
    with torch.no_grad():model.weight[2:].add_(100)
    assert abs(float(method.extra_loss(model,x,y)))<1e-5
    with torch.no_grad():model.weight[0].add_(.1)
    old=method.old(x)[:,:2].detach();new=model(x)[:,:2]
    target=.7*4*F.kl_div(F.log_softmax(new/2,1),F.softmax(old/2,1),reduction='batchmean')
    assert torch.allclose(method.extra_loss(model,x,y),target,atol=1e-6)
    assert float(target)>0


def test_storage_counts_alias_once_and_separate_teacher():
    device=get_device(); x=torch.zeros(13,device=device)
    assert storage_bytes(x,x[:3],{'alias':x})==13*4
    assert storage_bytes(x,x.clone())==2*13*4
    model=torch.nn.Linear(3,4).to(device)
    method=SeenLwF(1,device)
    method.on_experience_end(model,torch.arange(2),torch.zeros(2,3,device=device),torch.tensor([0,1],device=device))
    assert storage_bytes(model,method)==2*storage_bytes(model)
