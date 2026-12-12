import torch

from sentinel.federation.concept_matching import ConceptModelBank, select_concept_model
from sentinel.modules.m2_online_learner import OnlineLearner


def test_matching_tracks_persistent_distance_and_retains_unmatched_global():
    device = torch.device("cuda")
    bank = ConceptModelBank([[torch.tensor([0.0], device=device)], [torch.tensor([10.0], device=device)]])
    first = bank.match([[torch.tensor([1.0], device=device)], [torch.tensor([9.0], device=device)]])
    assert [r["global"] for r in first] == [0, 1]
    assert bank.distance_records == [1.0, 1.0]
    second = bank.match([[torch.tensor([1.5], device=device)], [torch.tensor([5.0], device=device)]])
    assert second[0]["global"] == 0 and second[1]["global"] is None
    assert bank.distance_records == [0.5, 1.0]
    assert float(bank.models[0][0]) == 1.5 and float(bank.models[1][0]) == 9.0


def test_client_selection_uses_local_loss():
    device = torch.device("cuda")
    model = OnlineLearner(2, 2, use_adapter=False).to(device)
    first = [torch.zeros_like(p) for p in model.parameters()]
    second = [p.clone() for p in first]
    first[-1][0] = 5
    second[-1][1] = 5
    x = torch.zeros(10, 2, device=device)
    chosen, losses = select_concept_model(model, [first, second], x, torch.ones(10, dtype=torch.long, device=device))
    assert chosen == 1 and losses[1] < losses[0]
