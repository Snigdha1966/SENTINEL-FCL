"""Unified training/eval entry point, driven by Hydra.

GPU-ONLY: calls get_device() first and aborts loudly if CUDA is missing — no CPU
fallback (Golden Rules, Section 1). For Phase 0 this runs the "empty pipeline":
verify device, set seed, optionally init W&B, and exit cleanly. Later phases
dispatch on cfg.module (m1..m6).

Usage (on the GPU):
    python -m sentinel.train                 # empty pipeline (Phase 0 smoke)
    python -m sentinel.train module=m2       # (later phases)
"""
from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from sentinel.utils import assert_cuda, get_device, run_timestamp, set_seed
from sentinel.utils.logging import get_logger


def _maybe_init_wandb(cfg: DictConfig, run_id: str):
    if not cfg.get("wandb", {}).get("enabled", False):
        return None
    try:
        import wandb
    except ImportError:
        get_logger().warning("wandb not installed; skipping experiment tracking.")
        return None
    module = cfg.get("module", "m0")
    return wandb.init(
        project=cfg.wandb.get("project", "sentinel-fcl"),
        name=f"sentinel-{module}-{run_id}",
        tags=[cfg.get("module_tag", "M0_infra"), f"phase{cfg.get('phase', 0)}"],
        config=OmegaConf.to_container(cfg, resolve=True),
        mode=cfg.wandb.get("mode", "online"),
    )


@hydra.main(version_base=None, config_path="../configs", config_name="sentinel")
def main(cfg: DictConfig) -> None:
    log = get_logger()
    run_id = run_timestamp()

    # 1. GPU guard FIRST — abort if CUDA is missing.
    assert_cuda()
    device = get_device()

    # 2. Reproducibility.
    set_seed(cfg.get("seed", 0), deterministic=cfg.get("deterministic", True))

    # 3. Optional experiment tracking.
    run = _maybe_init_wandb(cfg, run_id)

    module = cfg.get("module", None)
    log.info("Run id: %s | device: %s | module: %s", run_id, device, module)
    log.info("Config:\n%s", OmegaConf.to_yaml(cfg))

    if module in (None, "m0", "none"):
        log.info("Phase 0 empty pipeline: environment verified on GPU. Nothing to train.")
    elif module == "m2":
        from sentinel.experiments import m2_baseline

        m2_baseline.run(cfg, device, run_id, wandb_run=run)
    elif module == "m1":
        from sentinel.experiments import m1_drift

        m1_drift.run(cfg, device, run_id, wandb_run=run)
    elif module == "m1d":
        from sentinel.experiments import m1_driftgen

        m1_driftgen.run(cfg, device, run_id, wandb_run=run)
    elif module == "m3":
        from sentinel.experiments import m3_loop

        m3_loop.run(cfg, device, run_id, wandb_run=run)
    elif module == "m4":
        from sentinel.experiments import m4_sync

        m4_sync.run(cfg, device, run_id, wandb_run=run)
    elif module == "m4a":
        from sentinel.experiments import m4_async

        m4_async.run(cfg, device, run_id, wandb_run=run)
    elif module == "m7":
        from sentinel.experiments import m7_privacy

        m7_privacy.run(cfg, device, run_id, wandb_run=run)
    elif module == "m7a":
        from sentinel.experiments import m7a_eventbit

        m7a_eventbit.run(cfg, device, run_id, wandb_run=run)
    elif module == "m7p":
        from sentinel.experiments import m7p_protodp

        m7p_protodp.run(cfg, device, run_id, wandb_run=run)
    elif module == "m9v":
        from sentinel.experiments import m9_flwr_validate

        m9_flwr_validate.run(cfg, device, run_id, wandb_run=run)
    elif module == "m9b":
        from sentinel.experiments import m9_baselines

        m9_baselines.run(cfg, device, run_id, wandb_run=run)
    elif module == "m9b2":
        from sentinel.experiments import m9_baselines2

        m9_baselines2.run(cfg, device, run_id, wandb_run=run)
    elif module == "m9f":
        from sentinel.experiments import m9_fedanomaly

        m9_fedanomaly.run(cfg, device, run_id, wandb_run=run)
    elif module == "m9o":
        from sentinel.experiments import m9_fedoverlap

        m9_fedoverlap.run(cfg, device, run_id, wandb_run=run)
    elif module == "m9d":
        from sentinel.experiments import m9_driftfed

        m9_driftfed.run(cfg, device, run_id, wandb_run=run)
    elif module == "m6":
        from sentinel.experiments import m6_avenue

        m6_avenue.run(cfg, device, run_id, wandb_run=run)
    elif module == "m6u":
        from sentinel.experiments import m6_ucf

        m6_ucf.run(cfg, device, run_id, wandb_run=run)
    elif module == "m5":
        from sentinel.experiments import m5_explain

        m5_explain.run(cfg, device, run_id, wandb_run=run)
    elif module == "gt":
        from sentinel.experiments import green_trigger

        green_trigger.run(cfg, device, run_id, wandb_run=run)
    elif module == "gtf":
        from sentinel.experiments import green_federated

        green_federated.run(cfg, device, run_id, wandb_run=run)
    else:
        raise NotImplementedError(
            f"module='{module}' not yet implemented. See roadmap (Section 7)."
        )

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
