"""Instrumented Algorithm-R reservoir for contamination diagnostics.

The diagnostic tags never affect selection or scoring; they only audit bank contents.
The selection recurrence matches ContinualAnomalyHead's reservoir mode.
"""
import torch

from sentinel.modules.m6_anomaly_head import ContinualAnomalyHead


class AuditedReservoir(ContinualAnomalyHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.anomaly_tags = torch.empty(0, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def offer(self, features, tags):
        for vec, tag in zip(features, tags):
            self._seen += 1
            if len(self.bank) < self.memory_size:
                self.bank = torch.cat([self.bank, vec.view(1, -1)], 0)
                self.anomaly_tags = torch.cat([self.anomaly_tags, tag.bool().view(1).to(self.device)])
            else:
                j = int(torch.randint(0, self._seen, (1,), generator=self._gen))
                if j < self.memory_size:
                    self.bank[j] = vec
                    self.anomaly_tags[j] = tag

    @property
    def bank_anomaly_fraction(self):
        return float(self.anomaly_tags.float().mean()) if len(self.bank) else 0.0
