"""CORe50 indexing for single-pass temporal streaming.

CORe50 images live at:  <root>/core50/core50_128x128/s{1..11}/o{1..50}/C_ss_oo_fff.png
- 11 sessions (acquisition runs; lighting/background vary -> natural domain shift)
- 50 objects, grouped into 10 categories (objects o1-o5 -> cat 0, o6-o10 -> cat 1, ...)
- frames within (session, object) are in temporal capture order (fff).

We build a flat index in temporal order (session, object, frame). The frozen
backbone then embeds each frame ONCE; all later modules consume the cache.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# filename like: C_03_07_042.png  -> session 3, object 7, frame 42
_FNAME_RE = re.compile(r"C_(\d+)_(\d+)_(\d+)\.png$", re.IGNORECASE)

N_SESSIONS = 11
N_OBJECTS = 50
N_CATEGORIES = 10


def object_to_category(obj_1based: int) -> int:
    """Objects o1..o50 -> categories 0..9 (5 objects per category)."""
    return (obj_1based - 1) // 5


@dataclass(frozen=True)
class Core50Sample:
    relpath: str  # relative to the images root
    session: int  # 1..11
    obj: int      # 1..50
    category: int # 0..9
    frame: int


def find_images_root(data_root: str | Path) -> Path:
    """Locate the core50_128x128 image directory under data_root."""
    root = Path(data_root)
    for cand in (root / "core50" / "core50_128x128", root / "core50_128x128", root):
        if (cand / "s1").is_dir():
            return cand
    raise FileNotFoundError(
        f"Could not find core50_128x128 (expected a 's1' dir) under {root}"
    )


def build_index(
    data_root: str | Path,
    sessions: list[int] | None = None,
) -> list[Core50Sample]:
    """Return samples in single-pass temporal order: session, object, frame ascending.

    `sessions` optionally restricts to a subset (e.g. train sessions).
    """
    images_root = find_images_root(data_root)
    sessions = sessions or list(range(1, N_SESSIONS + 1))
    samples: list[Core50Sample] = []
    for s in sessions:
        sdir = images_root / f"s{s}"
        if not sdir.is_dir():
            continue
        for odir in sorted(sdir.iterdir(), key=lambda p: _obj_num(p.name)):
            if not odir.is_dir():
                continue
            for img in sorted(odir.glob("*.png"), key=lambda p: _frame_num(p.name)):
                m = _FNAME_RE.search(img.name)
                if not m:
                    continue
                sess, obj, frame = int(m.group(1)), int(m.group(2)), int(m.group(3))
                samples.append(
                    Core50Sample(
                        relpath=str(img.relative_to(images_root)).replace("\\", "/"),
                        session=sess,
                        obj=obj,
                        category=object_to_category(obj),
                        frame=frame,
                    )
                )
    if not samples:
        raise RuntimeError(f"No CORe50 images found under {images_root}")
    return samples


def _obj_num(name: str) -> int:
    m = re.search(r"o(\d+)", name)
    return int(m.group(1)) if m else 0


def _frame_num(name: str) -> int:
    m = _FNAME_RE.search(name)
    return int(m.group(3)) if m else 0
