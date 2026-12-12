"""Device-guard tests. These verify the guard's LOGIC without needing a GPU, so
they can run anywhere; the real GPU check happens at runtime on the remote host."""
from unittest import mock

import pytest

from sentinel.utils import device as device_mod


def test_get_device_raises_without_cuda():
    with mock.patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="MUST run on the GPU"):
            device_mod.get_device()


def test_get_device_returns_cuda_when_available():
    with mock.patch("torch.cuda.is_available", return_value=True):
        dev = device_mod.get_device()
        assert dev.type == "cuda"
