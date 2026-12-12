import pytest
import torch
from scripts.journal_fair_baselines_stable import ClippedSGD
from sentinel.utils import get_device


def test_common_clipping_bounds_update_and_rejects_nonfinite_before_step():
    device=get_device();parameter=torch.nn.Parameter(torch.zeros(2,device=device))
    opt=ClippedSGD([parameter],lr=.1)
    parameter.grad=torch.tensor([300.,400.],device=device);opt.step()
    assert torch.allclose(parameter.norm(),torch.tensor(1.,device=device),atol=1e-5)
    before=parameter.detach().clone();parameter.grad=torch.tensor([float('inf'),1.],device=device)
    with pytest.raises(FloatingPointError):opt.step()
    assert torch.equal(before,parameter)
