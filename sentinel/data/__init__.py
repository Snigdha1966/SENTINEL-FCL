"""Data loaders, streaming, and frozen-backbone feature caching.

Datasets (staged on the GPU under data, DVC-tracked):
CORe50, Stream-51 (streaming CL); CUHK Avenue, UCF-Crime, ShanghaiTech
(surveillance anomaly); UCF-Crime-DVS (event modality).

Key speed trick (Section 6): the backbone is frozen, so each frame is embedded
once on the GPU and cached; all later training uses cached vectors. Each dataset
is split into per-client temporal streams to simulate cameras.
"""
from .core50 import Core50Sample, build_index, object_to_category
from .stream import (
    FeatureCache,
    TemporalStream,
    class_incremental_split,
    make_client_streams,
)

__all__ = [
    "Core50Sample",
    "build_index",
    "object_to_category",
    "FeatureCache",
    "TemporalStream",
    "class_incremental_split",
    "make_client_streams",
]
