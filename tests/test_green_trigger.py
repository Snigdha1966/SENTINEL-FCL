"""Tests for the energy-aware trigger (Green-AI paper): energy ledger, FLOP models, trigger modes."""
import torch

from sentinel.energy import (EnergyConstants, EnergyLedger, flops_stage1, flops_stage2_mmd,
                             flops_local_update)
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.triggers import EnergyTrigger


def test_energy_ledger_joules_and_gco2():
    led = EnergyLedger(EnergyConstants(e_flop_j=1e-11, e_bit_j=1e-7, grid_gco2_per_kwh=475.0))
    led.add_flops("stage2_mmd", 1e12)          # 1e12 FLOPs * 1e-11 = 10 J
    led.add_comm_bytes(1_000_000)              # 1e6 B * 8 * 1e-7 = 0.8 J
    assert abs(led.j["stage2_mmd"] - 10.0) < 1e-9
    assert abs(led.j["communication"] - 0.8) < 1e-9
    assert abs(led.total_j() - 10.8) < 1e-9
    # gCO2 = J/3.6e6 * grid
    assert abs(led.gco2(3.6e6) - 475.0) < 1e-6
    # adaptation excludes feature_extract
    led.add_flops("feature_extract", 1e12)
    assert abs(led.adaptation_j() - 10.8) < 1e-9 and led.total_j() > led.adaptation_j()


def test_flops_stage2_dominates_stage1():
    D, bs = 512, 32
    assert flops_stage2_mmd(bs, bs, D) > 100 * flops_stage1(D, bs)   # MMD is ~250x the cheap gate
    assert flops_local_update(D, 256, 10, bs, 2) > 0


def _fake_batches(n, D, seed=0):
    g = torch.Generator().manual_seed(seed)
    # two regimes to create a distribution shift halfway
    a = torch.randn(n // 2, bs_ := 8, D, generator=g)
    b = torch.randn(n - n // 2, bs_, D, generator=g) + 3.0
    return list(a) + list(b)


def test_modes_floor_and_ceiling():
    D = 16
    s = DriftSentinel(ref_mode="previous", seed=0)
    led = EnergyLedger()
    nofire = EnergyTrigger("no_update", s, D, {}, seed=0)
    allfire = EnergyTrigger("every_batch", DriftSentinel(ref_mode="previous", seed=0), D, {}, seed=0)
    fires_no, fires_all = 0, 0
    for x in _fake_batches(40, D):
        fires_no += int(nofire.step(x, None, led).fire)
        fires_all += int(allfire.step(x, None, led).fire)
    assert fires_no == 0                 # floor never fires
    assert fires_all == 40               # ceiling always fires
    # every_batch does no Stage-2 -> no MMD energy charged
    assert led.j.get("stage2_mmd", 0.0) == 0.0


def test_budget_controller_tracks_target():
    D = 16
    s = DriftSentinel(ref_mode="previous", seed=0)
    led = EnergyLedger()
    trig = EnergyTrigger("budget_ctrl", s, D, {"rho_star": 0.3, "eta": 0.1, "rho_window": 30, "tau0": 0.6}, seed=0)
    rho = []
    for x in _fake_batches(400, D):
        r = trig.step(x, None, led)
        rho.append(r.rho_hat)
    realised = sum(1 for r in trig.rho_traj[-100:]) and (sum(trig.rho_traj[-100:]) / 100)
    # after warm-up the realised update fraction sits near the 0.3 target (loose band)
    assert 0.15 < realised < 0.45
    # tau stayed in [0,1]
    assert all(0.0 <= t <= 1.0 for t in trig.tau_traj)
