"""Faithful continual-learning method implementations for the Phase-9 comparison.

One interface, one training loop (sentinel/experiments/m9_baselines.py runs it), so all
methods share the SAME frozen features, class-IL stream, budget, and seeds. Each method
plugs into these hooks:

  observe_batch(model, x, y, unc, is_drift)   # update memory/state from a batch
  replay(n) -> (feats, labels) | None         # replay batch mixed into the loss
  extra_loss(model, x, y) -> tensor|0         # EWC penalty / LwF distillation term
  custom_update(model, opt, x, y, replay)     # if set, method owns the whole SGD step
  on_experience_end(model, rows, emb, labels) # task-boundary hook (Fisher/snapshot/exemplars)
  n_vectors() -> int                          # stored real/proto vectors (memory accounting)

External methods are faithful reimplementations of the published CORE mechanism (guided by
the official FCL-Online code / the FedAGC ICCV-2025 paper — no official FedAGC code exists);
NOT the authors' code. Labeled as such.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from sentinel.experiments.memory_strategies import CentroidMemory, ReservoirER
from sentinel.modules.m3_prototype_memory import PrototypeMemory


# ---------------------------------------------------------------- base / simple
class Naive:
    def observe_batch(self, *a, **k): pass
    def replay(self, n): return None
    def extra_loss(self, model, x, y): return 0.0
    custom_update = None
    def on_experience_end(self, *a, **k): pass
    def n_vectors(self): return 0


class ER(Naive):
    """Experience Replay (reservoir, real samples)."""
    def __init__(self, feat_dim, budget, device, seed):
        self.mem = ReservoirER(feat_dim, budget=budget, device=device, seed=seed)
    def observe_batch(self, model, x, y, unc=None, is_drift=False):
        self.mem.add(x, y)
    def replay(self, n): return self.mem.replay(n)
    def n_vectors(self): return self.mem.n_vectors()


class FCLOnline(Naive):
    """FCL-Online [7] core (reimpl, guided by MLO-lab/online-FCL): class-balanced,
    UNCERTAINTY-STEP memory -- keep a spread across the uncertainty range per class
    (not top-k), which preserves diverse, informative replay."""
    def __init__(self, feat_dim, budget, device, seed):
        self.budget = budget; self.device = device
        self.x = torch.empty((0, feat_dim), device=device)
        self.y = torch.empty((0,), dtype=torch.long, device=device)
        self.u = torch.empty((0,), device=device)
        self._gen = torch.Generator(device=device).manual_seed(seed)

    def observe_batch(self, model, x, y, unc=None, is_drift=False):
        if unc is None:
            unc = torch.ones(x.shape[0], device=self.device)
        self.x = torch.cat([self.x, x.detach()], 0)
        self.y = torch.cat([self.y, y], 0)
        self.u = torch.cat([self.u, unc.detach().to(self.device)], 0)
        if self.x.shape[0] > self.budget:
            self._compress()

    def _compress(self):
        classes = self.y.unique()
        per = max(1, self.budget // max(1, len(classes)))
        keep = []
        for c in classes.tolist():
            idx = torch.nonzero(self.y == c, as_tuple=True)[0]
            if idx.numel() > per:
                order = idx[self.u[idx].argsort()]            # sort by uncertainty
                step = order.numel() / per
                sel = order[(torch.arange(per, device=self.device) * step).long()]  # STEP spread
                idx = sel
            keep.append(idx)
        keep = torch.cat(keep)
        self.x, self.y, self.u = self.x[keep], self.y[keep], self.u[keep]

    def replay(self, n):
        if self.x.shape[0] == 0: return None
        sel = torch.randint(0, self.x.shape[0], (n,), generator=self._gen, device=self.device)
        return self.x[sel].clone(), self.y[sel].clone()
    def n_vectors(self): return int(self.x.shape[0])


class FedAGC(Naive):
    """FedAGC (Zhang et al., ICCV 2025) core (reimpl, no official code available):
    centroid-based representative rehearsal memory (CBRSS), built at task boundaries, +
    ASYMMETRIC multi-objective gradient correction (ACGU).

    The paper casts the update as a MULTI-OBJECTIVE optimization over the new-task gradient
    g_new (CE on the current batch) and the memory-rehearsal gradient g_mem (CE on the
    centroid exemplars), and derives "more effective gradients" than plain replay. We
    reimplement this as the MGDA min-norm Pareto-descent combination
        g = alpha*g_new + (1-alpha)*g_mem,   alpha = argmin_a ||a*g_new + (1-a)*g_mem||^2,
    with an ASYMMETRY floor: when the two objectives CONFLICT (g_new . g_mem < 0) the
    memory (old-task) objective is guaranteed at least `asym_floor` weight, so old knowledge
    is protected more strongly than symmetric MGDA would (the "asymmetric" in ACGU).

    Regime caveat (honest): gradient correction presumes a TRAINABLE shared representation
    to steer; on FROZEN features it only touches the small adapter+linear head, so it has
    little representational room to help vs. replay methods. See re-measured table.
    """
    def __init__(self, feat_dim, budget, device, seed, per_class, asym_floor=0.5, rehearsal_bs=None):
        self.mem = CentroidMemory(feat_dim, per_class=per_class, device=device, seed=seed)
        self.device = device; self._gen = torch.Generator(device=device).manual_seed(seed)
        self.has_mem = False
        self.asym_floor = float(asym_floor)   # min weight on the memory objective under conflict
        self.rehearsal_bs = rehearsal_bs      # None -> match the current batch size

    def observe_batch(self, *a, **k): pass  # memory is built at task boundaries only (CBRSS)

    def on_experience_end(self, model, rows, emb, labels):
        # centroid representatives for the classes in this task (class-balanced, per_class each)
        self.mem.add(emb[rows], labels[rows], is_drift=True)
        self.has_mem = True

    def replay(self, n): return None  # correction (not loss-replay) is the mechanism

    @staticmethod
    def _flat_grad(model):
        return torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None])

    @staticmethod
    def _mgda_alpha(g_new, g_mem):
        """Closed-form MGDA min-norm weight for the 2-objective case:
        alpha = argmin_a ||a*g_new + (1-a)*g_mem||^2 = (g_mem-g_new).g_mem / ||g_new-g_mem||^2."""
        diff = g_new - g_mem
        denom = diff.dot(diff) + 1e-12
        return ((g_mem - g_new).dot(g_mem) / denom).clamp(0.0, 1.0)

    def custom_update(self, model, opt, x, y, replay):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        g_new = self._flat_grad(model)
        if self.has_mem:
            rb = self.rehearsal_bs or x.shape[0]
            rx, ry = self.mem.replay(rb)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(rx), ry).backward()
            g_mem = self._flat_grad(model)
            alpha = self._mgda_alpha(g_new, g_mem)                 # multi-objective (Pareto) weight
            if g_new.dot(g_mem) < 0:                               # conflict -> protect old (ASYMMETRIC)
                alpha = torch.clamp(alpha, max=1.0 - self.asym_floor)
            g = alpha * g_new + (1.0 - alpha) * g_mem
            opt.zero_grad(set_to_none=True)
            off = 0
            for p in model.parameters():
                nn = p.numel(); p.grad = g[off:off + nn].view_as(p).clone(); off += nn
        opt.step()
    def n_vectors(self): return self.mem.n_vectors()


class EWC(Naive):
    """Elastic Weight Consolidation (Kirkpatrick 2017), ONLINE variant: a single running
    diagonal Fisher + reference params, updated at each task boundary. No exemplars."""
    def __init__(self, model, lam, device, fisher_samples=512, fisher_batch_size=32, seed=0, decay=1.0):
        self.lam = lam; self.device = device
        self.fisher = None; self.star = None
        self.fisher_samples = fisher_samples
        self.fisher_batch_size = fisher_batch_size
        self.decay = decay
        self._gen = torch.Generator().manual_seed(seed)
        self.fisher_diagnostics = []

    def extra_loss(self, model, x, y):
        if self.fisher is None: return 0.0
        loss = 0.0
        for (n, p), f, s in zip(model.named_parameters(), self.fisher, self.star):
            loss = loss + (f * (p - s).pow(2)).sum()
        return 0.5 * self.lam * loss

    def on_experience_end(self, model, rows, emb, labels, batch=256):
        # Empirical Fisher is the mean of SQUARED PER-OBSERVATION gradients.
        # Squaring a minibatch's average gradient lets examples cancel and is
        # not the same estimator. Use vmap for per-observation gradients.
        from torch.func import functional_call, grad, vmap
        if len(rows) > self.fisher_samples:
            rows = rows[torch.randperm(len(rows), generator=self._gen)[:self.fisher_samples]]
        model.eval()
        named_parameters = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        params = [p for p in model.parameters()]
        fish = [torch.zeros_like(p) for p in params]
        names = list(named_parameters)

        def observation_loss(parameters, buffers, feature, label):
            logits = functional_call(model, (parameters, buffers), (feature.unsqueeze(0),))
            return F.cross_entropy(logits, label.unsqueeze(0))

        observation_gradient = grad(observation_loss)
        n = 0
        for s in range(0, len(rows), self.fisher_batch_size):
            sel = rows[s:s + self.fisher_batch_size]
            per_observation = vmap(observation_gradient, in_dims=(None, None, 0, 0))(
                named_parameters, buffers, emb[sel], labels[sel])
            for i, name in enumerate(names):
                fish[i] += per_observation[name].detach().square().sum(0)
            n += len(sel)
        fish = [f / max(1, n) for f in fish]
        if not all(bool(torch.isfinite(f).all()) for f in fish):
            raise FloatingPointError("non-finite per-observation empirical Fisher")
        if self.fisher is None:
            self.fisher = fish
        else:
            self.fisher = [self.decay * fo + fn for fo, fn in zip(self.fisher, fish)]
        self.star = [p.detach().clone() for p in params]
        self.fisher_diagnostics.append({"n_examples": n, "decay": self.decay,
                                        "diagonal_sum": sum(float(f.sum()) for f in fish),
                                        "diagonal_max": max(float(f.max()) for f in fish),
                                        "finite": all(bool(torch.isfinite(f).all()) for f in fish)})
        model.zero_grad(set_to_none=True)


class LwF(Naive):
    """Learning without Forgetting (Li & Hoiem 2017): distill the OLD model's soft outputs
    on new data (KL, temperature T). No exemplars."""
    def __init__(self, alpha, T, device):
        self.alpha = alpha; self.T = T; self.old = None

    def extra_loss(self, model, x, y):
        if self.old is None: return 0.0
        with torch.no_grad():
            old_logits = self.old(x)
        T = self.T
        p_old = F.log_softmax(old_logits / T, dim=1)
        p_new = F.log_softmax(model(x) / T, dim=1)
        return self.alpha * T * T * F.kl_div(p_new, p_old, log_target=True, reduction="batchmean")

    def on_experience_end(self, model, rows, emb, labels):
        self.old = copy.deepcopy(model).eval()
        for p in self.old.parameters():
            p.requires_grad_(False)


class Sentinel(Naive):
    """SENTINEL M1+M3: drift-gated compressed prototypes + replay (ours)."""
    def __init__(self, feat_dim, budget, per_concept, device, seed, drift_gate=True):
        self.mem = PrototypeMemory(feat_dim, budget=budget, per_concept=per_concept, device=device)
        self.drift_gate = drift_gate
        self._gen = torch.Generator(device=device).manual_seed(seed)
    def observe_batch(self, model, x, y, unc=None, is_drift=False):
        self.mem.update(x, y, allow_grow=(is_drift or not self.drift_gate))
    def replay(self, n): return self.mem.replay(n, generator=self._gen)
    def n_vectors(self): return len(self.mem)
