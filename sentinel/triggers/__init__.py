"""Config-gated triggering mechanisms for the energy-aware loop (Green-AI paper).

Modes: fixed_mmd (baseline), cascade (G1 cheap-gate), budget_ctrl (G2 energy-budget controller),
periodic, random, every_batch (ceiling), no_update (floor). The existing loop's behaviour is
reproduced exactly by `fixed_mmd`; everything else is additive.
"""
from sentinel.triggers.energy_trigger import EnergyTrigger, TrigReading, TRIGGER_MODES

__all__ = ["EnergyTrigger", "TrigReading", "TRIGGER_MODES"]
