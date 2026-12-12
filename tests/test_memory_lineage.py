import pytest
from scripts.journal_memory_lineage import mix,measure
from sentinel.utils import get_device


def test_nominal_mixture_retains_history_instead_of_only_latest_key():
    get_device()
    first=mix({'train_v1_b1':1.},{'test_v2_b0':1.})
    final=mix(first,{'test_v2_b1':1.})
    assert final=={'train_v1_b1':.25,'test_v2_b0':.25,'test_v2_b1':.5}
    row=measure([final],{'test_v2_b0':1.,'test_v2_b1':.5})
    assert row['mean_nominal_anomaly_fraction']==.5
    assert row['vectors_with_any_anomaly_ancestry']==1
    with pytest.raises(AssertionError):measure([{'server_0':1.}],{})
