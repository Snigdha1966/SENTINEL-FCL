import torch

from sentinel.experiments.audited_reservoir import AuditedReservoir
from sentinel.modules.m6_anomaly_head import ContinualAnomalyHead


def test_instrumented_reservoir_matches_existing_bank_and_tags_do_not_affect_selection():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(9)
    features = torch.randn(300, 4, generator=generator).to(device)
    tags = (torch.arange(300, device=device) % 3 == 0)
    reference = ContinualAnomalyHead(4, memory_size=17, device=device, seed=42)
    audited = AuditedReservoir(4, memory_size=17, device=device, seed=42)
    alternate = AuditedReservoir(4, memory_size=17, device=device, seed=42)
    reference.fit_stream(features)
    audited.offer(features, tags)
    alternate.offer(features, ~tags)
    assert torch.equal(reference.bank, audited.bank)
    assert torch.equal(audited.bank, alternate.bank)
    assert audited._seen == reference._seen == 300
    selected = torch.cdist(audited.bank, features).argmin(1)
    assert torch.equal(audited.anomaly_tags, tags[selected])
    assert torch.equal(audited.anomaly_tags, ~alternate.anomaly_tags)
