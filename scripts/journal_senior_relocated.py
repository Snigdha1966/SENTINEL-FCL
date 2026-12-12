"""Exact replay using real copied data and protected inputs at a new root.

This is a 36-case engineering check, not an independent statistical replication.
Frozen measured sources are imported without modification. No fresh sanitizer.
"""
from pathlib import Path
import shutil
import traceback

import torch

from scripts import journal_senior_clean as C
from scripts import journal_senior_extension as E
from sentinel.utils import get_device, set_seed


def equal(a, b, location='root'):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype
        assert torch.equal(a.cpu(), b.cpu()), location
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), location
        for k in a: equal(a[k], b[k], location + '/' + str(k))
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), location
        for i, (x, y) in enumerate(zip(a, b)): equal(x, y, location + '/' + str(i))
    else:
        assert a == b, location


def copy_checked(source, target, receipt):
    source = source.resolve()
    assert source.is_file() and not source.is_symlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    assert not target.exists()
    shutil.copyfile(source, target)
    assert target.resolve() != source and not target.is_symlink()
    h = E.sha(source)
    assert E.sha(target) == h
    receipt[str(target)] = {'source': str(source), 'sha256': h, 'bytes': target.stat().st_size}


def main():
    device = get_device()
    root = C.CLEAN / 'portable_relocated'
    assert not root.exists(), 'Never overwrite a replay receipt or partial attempt'
    p = E.read(C.CLEAN / 'protocol.json')
    for path, h in p['source_sha256'].items(): assert E.sha(path) == h, path
    root.mkdir()
    copies = {}; matched = []
    E.write(root / 'status.json', {'state': 'running', 'matched': matched})
    try:
        for dataset in p['datasets']:
            # Only already-complete reference identities may be replayed.
            cohort_name = dataset + '_s0_eps8'
            reference = C.CLEAN / 'primary' / cohort_name
            assert all((reference / (m + '.json')).exists() for m in p['methods'])
            partition = E.read(E.PRIMARY / (dataset + '_partition.json'))
            old_cache = Path('data/cache') / dataset / 'resnet18'
            cache = root / 'restored_datasets/cache' / dataset / 'resnet18'
            for name, expected in partition['input_sha256'].items():
                assert E.sha(old_cache / name) == expected
                copy_checked(old_cache / name, cache / name, copies)
            protected = root / 'restored_inputs'
            copy_checked(E.PRIMARY / (dataset + '_partition.json'), protected / (dataset + '_partition.json'), copies)
            for name in ['protected_moments.pt', 'privacy_ledger.json', 'frozen.json']:
                copy_checked(E.PRIMARY / cohort_name / name, protected / cohort_name / name, copies)
            E.write(root / 'INPUT_COPY_RECEIPT.json', copies)
            args = E.bargs(False); args.protected_input_root = protected.resolve()
            data = E.B.load_data(cache.resolve(), args, device)
            cohort = root / 'replay' / cohort_name
            boot, cal, streams, ledger, _, _ = E.B.prepare(data, args, 8., 0, cohort)
            assert E.sha(cohort / 'protected_moments.pt') == E.sha(reference / 'protected_moments.pt')
            streams = C.filter_streams(dataset, data, streams)
            new, probes, thresholds, ends, audit = E.S.probes_and_streams(data, streams)
            equal(audit, torch.load(reference / 'probe_partition.pt', map_location='cpu', weights_only=False))
            for method in p['methods']:
                cfg, cls = E.S.config_for(method, p['period'])
                observer = E.S.RetentionObserver(probes, thresholds, ends)
                set_seed(0)
                loop = E.S.instrumented_loop(boot, cal, new, cfg, 0, observer, cls)
                E.verify_old(loop, reference, method)
                saved = torch.load(reference / (method + '_probe_scores_and_states.pt'), map_location='cpu', weights_only=False)
                equal({'probe_scores': observer.rows, 'checkpoint_states': observer.states}, saved)
                metrics, _ = E.B.evaluate(loop, data, {}, {})
                record = E.read(reference / (method + '.json'))
                equal(metrics, record['metrics_public_benchmark_not_dp'])
                equal(E.retention_metrics(observer, data), record['retention'])
                matched.append([dataset, 0, 8., method])
                E.write(root / 'status.json', {'state': 'running', 'matched': matched})
                print('Exact relocated replay:', matched[-1], flush=True)
            del data
        assert len(matched) == 36
        E.write(root / 'verification.json', {'state': 'passed', 'identities': matched,
            'exact_checks': ['input bytes', 'probe partition', 'raw benchmark scores and rows',
                'protected client/server/alert traces', 'mechanism accounting',
                'probe scores', 'checkpoint model/local/remote banks', 'utility and retention metrics'],
            'input_copy_receipt_sha256': E.sha(root / 'INPUT_COPY_RECEIPT.json'),
            'source_sha256': E.sha(__file__), 'reference_protocol_sha256': E.sha(C.CLEAN / 'protocol.json'),
            'new_sanitizations': 0, 'source_inputs_are_real_copies_not_links': True,
            'scope': 'two seed0 epsilon8 complete18-arm engineering replays, not new independent cohort inference',
            'privacy': 'raw benchmark replay evidence is outside the DP output transcript'})
        E.write(root / 'status.json', {'state': 'complete', 'matched': matched})
    except BaseException:
        E.write(root / 'status.json', {'state': 'failed', 'matched': matched, 'error': traceback.format_exc()})
        raise


if __name__ == '__main__': main()
