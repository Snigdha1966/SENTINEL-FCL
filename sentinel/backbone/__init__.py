"""Frozen feature backbone (ResNet-18 / ViT-S).

The backbone is deliberately NOT trained (Section 8 guardrail). Every frame is
passed through it once on the GPU and its embedding is cached to disk; all later
training operates on cached feature vectors, not pixels.

Implemented in Phase 1 (M0_infra data + caching).
"""
