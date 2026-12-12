"""Tests for temporal streaming + per-client partition (no GPU / data needed)."""
import torch

from sentinel.data.stream import FeatureCache, TemporalStream, make_client_streams


def _synthetic_cache(n=30, d=8, n_sessions=3) -> FeatureCache:
    session = torch.tensor([(i % n_sessions) + 1 for i in range(n)], dtype=torch.int16)
    obj = torch.tensor([(i % 50) + 1 for i in range(n)], dtype=torch.int16)
    category = ((obj - 1) // 5).to(torch.int16)
    frame = torch.arange(n, dtype=torch.int32)
    return FeatureCache(
        embeddings=torch.arange(n * d, dtype=torch.float32).reshape(n, d),
        session=session, obj=obj, category=category, frame=frame,
        relpaths=[f"s{int(session[i])}/o{int(obj[i])}/f{i}.png" for i in range(n)],
        backbone="synthetic", feat_dim=d,
    )


def test_stream_single_pass_covers_all_rows():
    cache = _synthetic_cache(n=30)
    stream = TemporalStream(cache, batch_size=7)
    seen = 0
    last = -1
    for x, y, meta in stream:
        seen += x.shape[0]
        # temporal order preserved (rows strictly increasing)
        rows = meta["rows"].tolist()
        assert rows == sorted(rows) and rows[0] > last
        last = rows[-1]
    assert seen == len(cache)


def test_labels_category_and_object():
    cache = _synthetic_cache(n=10)
    assert torch.equal(cache.labels("category"), cache.category)
    assert torch.equal(cache.labels("obj"), cache.obj - 1)


def test_partition_by_session_is_disjoint_and_complete():
    cache = _synthetic_cache(n=30, n_sessions=3)
    clients = make_client_streams(cache, n_clients=3, scheme="by_session", batch_size=4)
    all_rows = torch.cat([c.rows for c in clients]).sort().values
    assert torch.equal(all_rows, torch.arange(len(cache)))
    # each client gets exactly one session's rows (3 sessions round-robin to 3 clients)
    for c in clients:
        sess = cache.session[c.rows].unique()
        assert len(sess) == 1


def test_partition_contiguous():
    cache = _synthetic_cache(n=30)
    clients = make_client_streams(cache, n_clients=3, scheme="contiguous", batch_size=4)
    assert [c.n_samples for c in clients] == [10, 10, 10]
    assert clients[0].rows[0] == 0 and clients[-1].rows[-1] == len(cache) - 1
