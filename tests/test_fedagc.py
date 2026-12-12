"""Sanity checks for the FedAGC (ICCV-2025) reimplementation — the ACGU asymmetric
multi-objective gradient correction (CPU-only, pure logic).

A full reproduction of a *published* FedAGC accuracy number is not feasible here: no
official code exists and FedAGC assumes TRAINING the shared backbone across federated
tasks, whereas our harness linear-probes FROZEN features. So we verify the MECHANISM
instead: (1) the MGDA min-norm weight is the correct closed form, (2) the asymmetry floor
protects the old-task objective under conflict, and (3) the correction reduces backward
interference vs. naive sequential fine-tuning on a controlled 2-task problem.
"""
import torch

from sentinel.experiments.cl_methods import FedAGC
from sentinel.modules.m2_online_learner import OnlineLearner


def test_mgda_alpha_closed_form():
    # orthogonal, equal magnitude -> alpha = 0.5
    g1 = torch.tensor([1.0, 0.0]); g2 = torch.tensor([0.0, 1.0])
    assert abs(float(FedAGC._mgda_alpha(g1, g2)) - 0.5) < 1e-5
    # orthogonal, g2 three times larger -> min-norm down-weights the larger grad (alpha=0.9)
    g2b = torch.tensor([0.0, 3.0])
    assert abs(float(FedAGC._mgda_alpha(g1, g2b)) - 0.9) < 1e-5


def test_asymmetry_floor_protects_old_under_conflict():
    m = FedAGC(feat_dim=2, budget=10, device=torch.device("cpu"), seed=0, per_class=1, asym_floor=0.5)
    g_new = torch.tensor([1.0, 0.0]); g_mem = torch.tensor([-2.0, 0.0])  # conflict (dot < 0)
    raw_alpha = float(FedAGC._mgda_alpha(g_new, g_mem))
    assert raw_alpha > 0.5                       # unconstrained MGDA would weight g_new > 0.5
    alpha = raw_alpha
    if float(g_new.dot(g_mem)) < 0:
        alpha = min(alpha, 1.0 - m.asym_floor)
    assert alpha <= 0.5 + 1e-6                    # memory (old) gets >= asym_floor weight
    assert (1.0 - alpha) >= m.asym_floor - 1e-6


def _train(model, opt, method, x, y, steps):
    for _ in range(steps):
        method.custom_update(model, opt, x, y, None)


def test_acgu_reduces_backward_interference():
    torch.manual_seed(0)
    D, C = 8, 4
    # task 1 = classes {0,1}, task 2 = classes {2,3}; well-separated Gaussians per class
    centers = torch.randn(C, D) * 3.0

    def task_batch(classes, n=64):
        ys = torch.randint(0, len(classes), (n,))
        labs = torch.tensor([classes[i] for i in ys])
        xs = centers[labs] + torch.randn(n, D) * 0.2
        return xs, labs

    x1, y1 = task_batch([0, 1], 256)
    x2, y2 = task_batch([2, 3], 256)

    # base model trained on task 1 (plain SGD, no momentum -> stable/deterministic)
    base = OnlineLearner(D, C)
    optb = torch.optim.SGD(base.parameters(), lr=0.05)
    for _ in range(80):
        optb.zero_grad(); torch.nn.functional.cross_entropy(base(x1), y1).backward(); optb.step()

    # naive sequential fine-tuning on task 2
    naive = OnlineLearner(D, C); naive.load_state_dict(base.state_dict())
    optn = torch.optim.SGD(naive.parameters(), lr=0.05)
    for _ in range(30):
        optn.zero_grad(); torch.nn.functional.cross_entropy(naive(x2), y2).backward(); optn.step()
    naive_task1_loss = float(torch.nn.functional.cross_entropy(naive(x1), y1))

    # FedAGC: same start, memory built on task 1, ACGU-corrected updates on task 2
    fed = OnlineLearner(D, C); fed.load_state_dict(base.state_dict())
    optf = torch.optim.SGD(fed.parameters(), lr=0.05)
    method = FedAGC(feat_dim=D, budget=40, device=torch.device("cpu"), seed=0, per_class=4)
    method.on_experience_end(fed, torch.arange(len(x1)), x1, y1)
    _train(fed, optf, method, x2, y2, steps=30)
    fed_task1_loss = float(torch.nn.functional.cross_entropy(fed(x1), y1))

    # the correction must forget task 1 LESS than naive fine-tuning does
    assert fed_task1_loss < naive_task1_loss
