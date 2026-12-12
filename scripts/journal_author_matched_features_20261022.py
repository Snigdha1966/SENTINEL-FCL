"""Matched supervised feature adapters. Pilot-only entry point until registration.

Does not reproduce native image Online-FCL or the frozen surveillance study.
All execution with data/models is restricted to the college GPU workspace.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m2_online_learner import OnlineLearner
from sentinel.modules.m3_prototype_memory import PrototypeMemory

BASE = Path('results/eval/journal_author_matched_features_20261022')
INPUT = BASE / 'input_audit_v2'
AUTHOR = Path('results/eval/journal_author_baselines_20261022/author_source')
CACHE = Path('data/cache/core50/resnet18')
EXPECTED_INPUT = '8aba6505f9c08c74d8689310017d31349e84e0382d73deb931d74e26bb0cab0f'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def native_function(path, name, namespace=None, class_name=None):
    """Compile the exact pinned AST, without importing optional author packages."""
    tree = ast.parse(Path(path).read_text())
    nodes = tree.body
    if class_name:
        nodes = next(x for x in nodes if isinstance(x, ast.ClassDef) and x.name == class_name).body
    node = deepcopy(next(x for x in nodes if isinstance(x, ast.FunctionDef) and x.name == name))
    node.decorator_list = []
    scope = {'torch': torch, 'np': np} if namespace is None else namespace
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), scope)
    return scope[name]


@lru_cache(maxsize=1)
def pinned_bi():
    return native_function(AUTHOR / 'utils/utils_memory.py', 'BI_LSE')


def bi_scores(logits):
    result, descending = pinned_bi()(logits)
    assert descending is True and torch.isfinite(result).all()
    return result


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def model_hash(model):
    h = hashlib.sha256()
    for name, x in model.state_dict().items():
        h.update(name.encode()); h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_tree_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    else:
        assert a == b, (type(a), type(b))


class Data:
    def __init__(self):
        assert torch.cuda.is_available()
        assert sha(INPUT / 'INPUT_MANIFEST.json') == EXPECTED_INPUT
        self.manifest = json.loads((INPUT / 'INPUT_MANIFEST.json').read_text())
        for name, rec in self.manifest['source_files'].items():
            assert sha(CACHE / name) == rec['sha256']
        assert sha(INPUT / 'EXACT_MEMBERSHIP.pt') == self.manifest['exact_membership_sha256']
        self.membership = torch.load(INPUT / 'EXACT_MEMBERSHIP.pt', weights_only=False)
        self.meta = self.membership['metadata']
        self.x = torch.load(CACHE / 'embeddings.pt', weights_only=False).to('cuda').float()
        self.y = self.meta['category'].to('cuda')
        self.d = self.x.shape[1]
        self.sessions = [c['session'] for c in self.manifest['clients']]

    def streams(self, seed, pilot):
        tasks = np.random.Generator(np.random.PCG64(seed)).permutation(10).reshape(5, 2).tolist()
        rows = self.membership['fit']
        streams = []
        for classes in tasks:
            client_rows = []
            for session in self.sessions:
                mask = (self.meta['session'][rows] == session) & torch.isin(self.meta['category'][rows], torch.tensor(classes))
                sel = rows[mask]
                if pilot:
                    sel = torch.cat([sel[self.meta['category'][sel] == k][:192] for k in classes]).sort().values
                assert len(sel) > 0
                client_rows.append(sel.tolist())
            streams.append(client_rows)
        assert len({r for task in streams for stream in task for r in stream}) == sum(len(s) for task in streams for s in task)
        return tasks, streams

    def evaluation_rows(self, pilot):
        rows = self.membership['validation']
        if pilot:
            rows = torch.cat([rows[(self.meta['session'][rows] == s) & (self.meta['category'][rows] == c)][:16]
                              for s in self.sessions for c in range(10)]).sort().values
        return rows


class ExampleMemory:
    def __init__(self, d, budget):
        self.budget = budget
        self.x = torch.empty(0, d, device='cuda')
        self.y = torch.empty(0, dtype=torch.long, device='cuda')
        self.t = torch.empty(0, device='cuda')
        self.ids = torch.empty(0, dtype=torch.long, device='cuda')
        self.peak_candidates = 0
        self.selection_calls = 0

    def update(self, x, y, ids, task, model, generator, use_bi):
        cx = torch.cat([self.x, x.detach()]); cy = torch.cat([self.y, y])
        ct = torch.cat([self.t, torch.full((len(y),), float(task), device='cuda')])
        ci = torch.cat([self.ids, ids])
        self.peak_candidates = max(self.peak_candidates, len(cx))
        classes = sorted(cy.unique().tolist()); keep = []
        for pos, lab in enumerate(classes):
            candidates = (cy == lab).nonzero().flatten()
            k = self.budget // len(classes) + int(pos < self.budget % len(classes))
            if len(candidates) > k:
                if use_bi:
                    # Exact author BI functional; adapted latent perturbations and stable ties.
                    was_training = model.training; model.eval()
                    with torch.no_grad():
                        z = torch.stack([model(cx[candidates] + .1 * torch.randn(cx[candidates].shape, generator=generator, device='cuda'))
                                         for _ in range(5)])
                    model.train(was_training)
                    scores = bi_scores(z)
                    chosen = torch.argsort(scores, descending=False, stable=True)[:k]
                    self.selection_calls += 1
                else:
                    chosen = torch.randperm(len(candidates), generator=generator, device='cuda')[:k]
                candidates = candidates[chosen]
            keep.append(candidates)
        chosen = torch.cat(keep)
        self.x, self.y, self.t, self.ids = (v[chosen].clone() for v in [cx, cy, ct, ci])
        assert len(self.x) <= self.budget and self.ids.unique().numel() == len(self.ids)
        assert torch.isfinite(self.x).all()

    def replay(self, generator):
        if not len(self.x):
            return None
        n = min(64, len(self.x))
        ids = torch.randint(len(self.x), (n,), generator=generator, device='cuda')
        return self.x[ids], self.y[ids]

    def state(self):
        return deepcopy(vars(self))


class Engine:
    def __init__(self, data, arm, budget, seed, lr=.01, pilot=True):
        seed_all(seed)
        self.data, self.arm, self.budget, self.seed, self.lr, self.pilot = data, arm, budget, seed, lr, pilot
        self.server = OnlineLearner(data.d, 10, hidden=256).cuda()
        self.initial_hash = model_hash(self.server)
        self.models = [deepcopy(self.server) for _ in data.sessions]
        self.optimizers = [self.optimizer(m) for m in self.models]
        self.generators = [torch.Generator(device='cuda').manual_seed(seed + 100003 * (i + 1)) for i in range(8)]
        self.detectors = [DriftSentinel(ref_mode='previous', min_threshold=.6, min_gap=3, seed=seed+i) for i in range(8)]
        self.memories = [None if arm == 0 else ExampleMemory(data.d, budget) if arm < 4 else
                         PrototypeMemory(data.d, budget=budget, device=torch.device('cuda')) for _ in range(8)]
        self.tasks, self.streams = data.streams(seed, pilot)
        self.task = self.tick = self.total_ticks = 0
        self.positions = [0] * 8; self.seen_task = [0] * 8; self.new_rows = [0] * 8
        self.events = [False] * 8; self.dmax = [0.] * 8
        self.has_global = False
        self.trace, self.stages, self.processed = [], [], []
        self.updates = self.uploads = self.downloads = self.aggregation_checks = 0
        self.bi_selection_calls = 0

    def optimizer(self, model):
        return torch.optim.SGD(model.parameters(), lr=self.lr, momentum=.9, weight_decay=0)

    def aggregate(self):
        selected = [c for c in range(8) if self.new_rows[c] > 0 and (self.arm != 5 or self.events[c])]
        record = {'task': self.task, 'tick': self.tick, 'selected': selected, 'new_rows': self.new_rows.copy(),
                  'seen_task': self.seen_task.copy(), 'dmax': self.dmax.copy()}
        if selected:
            weights = [self.seen_task[c] if self.arm in [2, 3] else self.new_rows[c] *
                       (self.dmax[c] + .001 if self.arm == 5 else 1.) for c in selected]
            weights = [w / sum(weights) for w in weights]
            old = deepcopy(self.server.state_dict()); reference = {}
            with torch.no_grad():
                for name, value in self.server.state_dict().items():
                    terms = [self.models[c].state_dict()[name] * w for c, w in zip(selected, weights)]
                    combined = torch.zeros_like(value)
                    for term in terms:
                        combined.add_(term)
                    expected = torch.stack(terms).sum(0)
                    if self.arm in [2, 3] and self.has_global:
                        combined = .5 * old[name] + .5 * combined
                        expected = .5 * old[name] + .5 * expected
                    assert torch.allclose(combined, expected, atol=1e-6, rtol=1e-6)
                    reference[name] = combined
                self.server.load_state_dict(reference)
                for cid, model in enumerate(self.models):
                    expected = {k: (v + model.state_dict()[k]) / 2 if self.arm in [2, 3] else v.clone()
                                for k, v in reference.items()}
                    model.load_state_dict(expected)
                    assert all(torch.equal(model.state_dict()[k], expected[k]) for k in expected)
                    self.optimizers[cid] = self.optimizer(model)
            self.has_global = True
            self.uploads += len(selected); self.downloads += 8; self.aggregation_checks += 1
            record['weights'] = weights; record['server_hash'] = model_hash(self.server)
        self.trace.append(record)
        self.events, self.dmax, self.new_rows = [False] * 8, [0.] * 8, [0] * 8

    def evaluate(self):
        before = model_hash(self.server); training = self.server.training
        self.server.eval(); rows = self.data.evaluation_rows(self.pilot)
        correct = torch.zeros(10, dtype=torch.long, device='cuda')
        count = torch.zeros_like(correct)
        with torch.no_grad():
            for start in range(0, len(rows), 4096):
                rr = rows[start:start+4096].to('cuda'); y = self.data.y[rr]
                good = self.server(self.data.x[rr]).argmax(1) == y
                correct += torch.bincount(y[good], minlength=10); count += torch.bincount(y, minlength=10)
        self.server.train(training)
        assert before == model_hash(self.server)
        return {'correct_by_class': correct.cpu().tolist(), 'count_by_class': count.cpu().tolist()}

    def step(self):
        assert self.task < 5
        for cid, model in enumerate(self.models):
            stream = self.streams[self.task][cid]; pos = self.positions[cid]
            rows = stream[pos:pos+64]
            if not rows:
                continue
            self.positions[cid] += len(rows); self.new_rows[cid] += len(rows); self.seen_task[cid] += len(rows)
            self.processed.extend(rows)
            ids = torch.tensor(rows, device='cuda'); x, y = self.data.x[ids], self.data.y[ids]
            reading = self.detectors[cid].update(x) if self.arm == 5 else None
            if reading:
                self.events[cid] |= reading.is_drift; self.dmax[cid] = max(self.dmax[cid], reading.d)
            allow = reading is None or self.detectors[cid].n_updates <= 20 or reading.is_drift
            mem = self.memories[cid]; gen = self.generators[cid]
            # Ingest current data before replay; this order is explicitly registered.
            if isinstance(mem, ExampleMemory):
                mem.update(x, y, ids, self.task, model, gen, self.arm == 3)
                assert set(mem.ids.tolist()).issubset(set(self.processed))
            elif isinstance(mem, PrototypeMemory):
                mem.update(x, y, allow_grow=allow)
                assert len(mem) <= self.budget
            if allow:
                replay = None if mem is None else mem.replay(gen) if isinstance(mem, ExampleMemory) else mem.replay(min(64, len(mem)), gen)
                model.train(); opt = self.optimizers[cid]; opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x), y)
                if replay is not None:
                    loss = loss + F.cross_entropy(model(replay[0]), replay[1])
                assert torch.isfinite(loss).item()
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
                assert torch.isfinite(grad).item()
                opt.step(); self.updates += 1
                assert all(torch.isfinite(p).all().item() for p in model.parameters())
        self.tick += 1; self.total_ticks += 1
        finished = all(self.positions[c] == len(self.streams[self.task][c]) for c in range(8))
        if self.tick % 5 == 0 or finished:
            self.aggregate()
        if finished:
            self.stages.append(self.evaluate())
            self.task += 1; self.tick = 0; self.positions = [0] * 8; self.seen_task = [0] * 8

    def state(self):
        return {'models': [deepcopy(m.state_dict()) for m in self.models], 'server': deepcopy(self.server.state_dict()),
                'optimizers': [deepcopy(o.state_dict()) for o in self.optimizers],
                'generators': [g.get_state().clone() for g in self.generators],
                'detectors': [{**deepcopy({k: v for k, v in vars(d).items() if k != '_gen'}),
                               '_generator_state': d._gen.get_state().clone()} for d in self.detectors],
                'memories': [None if m is None else deepcopy(vars(m)) for m in self.memories],
                'control': deepcopy({k: getattr(self, k) for k in ['task', 'tick', 'total_ticks', 'positions', 'seen_task',
                           'new_rows', 'events', 'dmax', 'has_global', 'trace', 'stages', 'processed', 'updates',
                           'uploads', 'downloads', 'aggregation_checks']})}

    def restore(self, state):
        self.server.load_state_dict(state['server'])
        for i in range(8):
            self.models[i].load_state_dict(state['models'][i]); self.optimizers[i].load_state_dict(state['optimizers'][i])
            self.generators[i].set_state(state['generators'][i])
            self.detectors[i].__dict__.update(deepcopy({k: v for k, v in state['detectors'][i].items() if k != '_generator_state'}))
            self.detectors[i]._gen.set_state(state['detectors'][i]['_generator_state'])
            if self.memories[i] is not None:
                self.memories[i].__dict__.update(deepcopy(state['memories'][i]))
        self.__dict__.update(deepcopy(state['control']))

    def run(self):
        while self.task < 5:
            self.step()
        assert len(self.processed) == len(set(self.processed))
        return self.state()


def source_parity(data):
    """Independent pinned source calls; algebra checks are not effectiveness."""
    seed_all(10000)
    z = torch.randn(5, 37, 10, device='cuda')
    actual = bi_scores(z)
    assert actual.unique().numel() == len(actual), 'Tie-free source-selector parity input required'
    independently = torch.logsumexp(z, -1).mean(0) - torch.logsumexp(z.mean(0), -1)
    assert torch.equal(actual, independently)
    namespace = {'torch': torch, 'np': np, 'compute_uncertainty_scores':
                 lambda *a, **k: (actual, True)}
    selector = native_function(AUTHOR / 'utils/utils_memory.py', 'uncertainty_sampling', namespace, 'Memory')
    args = SimpleNamespace(device='cuda')
    fake = SimpleNamespace(args=args, augmentations=None, seen_classes=set(range(10)))
    ids = torch.arange(37, device='cuda'); x = ids[:, None].float()
    chosen = selector(fake, None, x, ids, ids.float(), k_value=11, step_str='bottomk')[1]
    ours = torch.argsort(actual, stable=True)[:11]
    assert torch.equal(chosen, ours)
    template = OnlineLearner(data.d, 10).cuda()
    def initialize_model(args):
        return deepcopy(template), None, None
    scope = {'torch': torch, 'initialize_model': initialize_model}
    native_function(AUTHOR / 'utils/train_utils.py', 'modelAvg', scope)
    average = native_function(AUTHOR / 'utils/train_utils.py', 'FedAvg', scope)
    update = native_function(AUTHOR / 'utils/cl_utils.py', 'update_parameters', class_name='Client')
    models = [deepcopy(template), deepcopy(template)]
    with torch.no_grad():
        for p in models[1].parameters():
            p.add_(.01)
    for prior in [None, template]:
        clients = [SimpleNamespace(get_weight=lambda w=w: w,
                                   get_parameters=lambda m=m: list(m.parameters()),
                                   get_last_global_model=lambda p=prior: p) for w, m in zip([3, 7], models)]
        out = average(None, [0, 1], clients)
        for a, b, old, p in zip(models[0].parameters(), models[1].parameters(), template.parameters(), out.parameters()):
            expected = .3*a + .7*b
            if prior is not None:
                expected = .5*old + .5*expected
            torch.testing.assert_close(p, expected, atol=1e-7, rtol=1e-6)
        client = SimpleNamespace(model=deepcopy(models[0]))
        before = deepcopy(client.model.state_dict())
        update(client, out.state_dict())
        for key, value in client.model.state_dict().items():
            assert torch.equal(value, (before[key] + out.state_dict()[key])/2)
    probe = Engine(data, 5, 20, 10000)
    before = [model_hash(m) for m in [probe.server] + probe.models]
    probe.aggregate()
    assert before == [model_hash(m) for m in [probe.server] + probe.models]
    assert probe.uploads == probe.downloads == 0
    probe.new_rows[:2] = [1, 3]; probe.events[:2] = [True, True]; probe.dmax[:2] = [.2, .7]
    with torch.no_grad():
        for p in probe.models[0].parameters(): p.add_(.02)
        for p in probe.models[1].parameters(): p.sub_(.01)
    w0, w1 = .201, 3*.701
    expected = {k: (w0*v + w1*probe.models[1].state_dict()[k])/(w0+w1)
                for k, v in probe.models[0].state_dict().items()}
    probe.aggregate()
    for k, v in probe.server.state_dict().items():
        torch.testing.assert_close(v, expected[k], atol=1e-7, rtol=1e-6)
    assert all(model_hash(m) == model_hash(probe.server) for m in probe.models)
    assert probe.uploads == 2 and probe.downloads == 8
    return {'BI_function': 'exact', 'bottomk_direction_tie_free': 'exact',
            'author_server_first_and_prior_global': 'passed', 'author_client_half_blend': 'exact',
            'shared_empty_and_forced_event_branch_probes': 'passed; synthetic software probes only',
            'limits': 'Common adapter has no BatchNorm; not native image buffer parity; stable tie rule is an adaptation'}


def pilot_main():
    import traceback
    root = BASE / 'software_pilot_v1'
    root.mkdir(parents=True, exist_ok=False)
    atomic_json(root/'status.json', {'state': 'RUNNING', 'scope': 'software pilot only'})
    try:
        data = Data()
        registration = Path('docs/journal_revision_20261019/comparison_claim_audit_20261022/MATCHED_FEATURE_SOFTWARE_PILOT_20261022.md')
        dependencies = [Path(__file__), registration,
                        Path('docs/journal_revision_20261019/comparison_claim_audit_20261022/MATCHED_FEATURE_COMPARISON_DESIGN_20261022.md'),
                        Path('sentinel/modules/m1_drift_sentinel.py'), Path('sentinel/modules/m2_online_learner.py'),
                        Path('sentinel/modules/m3_prototype_memory.py'), AUTHOR/'utils/utils_memory.py',
                        AUTHOR/'utils/cl_utils.py', AUTHOR/'utils/train_utils.py']
        hashes = {str(p): sha(p) for p in dependencies}
        atomic_json(root/'REGISTRATION.json', {'source_sha256': hashes, 'input_manifest': EXPECTED_INPUT,
                    'seed': 10000, 'learning_rate': .01, 'prefix': 'first192 fitting rows per client/category',
                    'validation': 'first16 rows per client/category, no test evaluation',
                    'torch': torch.__version__, 'numpy': np.__version__, 'gpu': torch.cuda.get_device_name()})
        parity = source_parity(data)
        atomic_json(root/'SOURCE_PARITY.json', parity)
        receipts = []; init = None; stream_hash = None
        for arm in range(6):
            for budget in ([0] if arm == 0 else [20, 200]):
                name = f'A{arm}_B{budget}'; started = time.monotonic()
                first = Engine(data, arm, budget, 10000)
                if init is None:
                    init = first.initial_hash
                    stream_hash = hashlib.sha256(json.dumps(first.streams).encode()).hexdigest()
                assert first.initial_hash == init
                assert hashlib.sha256(json.dumps(first.streams).encode()).hexdigest() == stream_hash
                expected = first.run()
                torch.save(expected, root/f'{name}_complete.pt')
                del first
                second = Engine(data, arm, budget, 10000)
                assert_tree_equal(expected, second.run()); del second
                resumed = Engine(data, arm, budget, 10000)
                for _ in range(13):
                    resumed.step()
                torch.save(resumed.state(), root/f'{name}_mid.pt'); del resumed
                restored = Engine(data, arm, budget, 10000)
                restored.restore(torch.load(root/f'{name}_mid.pt', weights_only=False))
                assert_tree_equal(expected, restored.run())
                rec = {'case': name, 'state': 'PASSED', 'identical_repeat_and_disk_resume': True,
                       'processed': len(expected['control']['processed']), 'updates': expected['control']['updates'],
                       'aggregation_checks': expected['control']['aggregation_checks'],
                       'seconds': time.monotonic()-started,
                       'memory_rows': [0 if m is None else len(m.get('x', m.get('P'))) for m in expected['memories']]}
                if arm == 3:
                    rec['BI_selection_calls'] = sum(m['selection_calls'] for m in expected['memories'])
                    assert rec['BI_selection_calls'] > 0
                receipts.append(rec); atomic_json(root/'cases.json', receipts)
                print(json.dumps(rec), flush=True)
                del restored, expected
        assert all(sha(p) == h for p, h in hashes.items())
        atomic_json(root/'SOFTWARE_VERIFICATION.json', {'state': 'PASSED', 'cases': receipts,
                    'source_parity': parity, 'initial_model_sha256': init, 'stream_sha256': stream_hash,
                    'source_sha256': hashes, 'test_evaluated': False, 'primary_training_launched': False,
                    'limits': ['software verification only', 'supervised cached-feature adaptations',
                               'not native image fidelity or effectiveness ranking']})
        atomic_json(root/'status.json', {'state': 'PASSED', 'completed_cases': len(receipts), 'primary_training_launched': False})
    except Exception:
        atomic_json(root/'status.json', {'state': 'FAILED', 'traceback': traceback.format_exc(), 'primary_training_launched': False})
        raise


if __name__ == '__main__':
    pilot_main()
