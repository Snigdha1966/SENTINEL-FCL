"""ADWIN (ADaptive WINdowing) change detector — Bifet & Gavalda, SDM 2007 [ref 13].

Compact variance-aware ADWIN2: maintains a window of a scalar signal; whenever the window can be
split into an older/newer sub-window whose means differ by more than a Hoeffding-with-variance bound,
it flags a change and drops the older sub-window. Used as a change-detection *trigger* baseline for
the drifting-stream green-trigger experiment (R4): fire an M2 update whenever ADWIN detects drift in
the prequential-error signal.

Pure O(W) per update (W bounded by `max_window`); no torch — CPU scalar logic, deterministic.
"""
from __future__ import annotations

import math
from collections import deque


class ADWIN:
    def __init__(self, delta: float = 0.002, max_window: int = 512, min_sub: int = 5):
        self.delta = float(delta)
        self.max_window = int(max_window)
        self.min_sub = int(min_sub)          # min elements each side of a candidate split
        self.win: deque[float] = deque()
        self.total = 0.0
        self.total_sq = 0.0

    @property
    def width(self) -> int:
        return len(self.win)

    def _drop_left(self, k: int) -> None:
        for _ in range(k):
            v = self.win.popleft()
            self.total -= v
            self.total_sq -= v * v

    def update(self, value: float) -> bool:
        """Add one observation; return True iff a change was detected (older window dropped)."""
        v = float(value)
        self.win.append(v)
        self.total += v
        self.total_sq += v * v
        if len(self.win) > self.max_window:
            self._drop_left(len(self.win) - self.max_window)

        n = len(self.win)
        if n < 2 * self.min_sub:
            return False
        var = max(1e-12, self.total_sq / n - (self.total / n) ** 2)
        vals = list(self.win)
        # scan candidate split points from the OLDER side; cut at the first significant one
        n0, s0 = 0, 0.0
        for i in range(self.min_sub, n - self.min_sub + 1):
            # grow the older sub-window to size i
            while n0 < i:
                s0 += vals[n0]; n0 += 1
            n1 = n - n0
            s1 = self.total - s0
            m0, m1 = s0 / n0, s1 / n1
            m = 1.0 / (1.0 / n0 + 1.0 / n1)                 # inverse-harmonic effective size
            dprime = self.delta / max(1, n)
            eps = math.sqrt(2.0 / m * var * math.log(2.0 / dprime)) + (2.0 / 3.0) * math.log(2.0 / dprime) / m
            if abs(m0 - m1) > eps:
                self._drop_left(n0)                          # forget the stale older window
                return True
        return False
