"""Registered permuted-MNIST EWC pattern check; run only on the college GPU.

Phases are intentionally separate. Development may select lambda using only a
training holdout. Final uses the frozen selection and official test set once.
This is a qualitative check of Kirkpatrick et al.'s first A-to-B transition,
not a numerical reproduction of its published curve.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

from sentinel.experiments.cl_methods import EWC


ROOT = Path("results/eval/journal_ewc_published_sanity_v2_20261209")
DATA = Path("data/mnist_ewc_20261209")
GRID = (0.0, 10.0, 100.0, 1000.0, 10000.0)
FINAL_SEEDS = (0, 1, 2)
DEV_SEED = 424242
EPOCHS = 20
BATCH = 128
LEARNING_RATE = 0.001
FISHER_SAMPLES = 512
FISHER_BATCH = 32


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(784, 400), nn.ReLU(),
                                 nn.Linear(400, 400), nn.ReLU(),
                                 nn.Linear(400, 10))

    def forward(self, x):
        return self.net(x)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def require_gpu() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("College CUDA unavailable; CPU fallback is prohibited")
    return torch.device("cuda:0")


def sources() -> dict:
    paths = (Path(__file__), Path("sentinel/experiments/cl_methods.py"))
    return {p.as_posix(): sha(p) for p in paths}


def data_files() -> dict:
    raw = DATA / "MNIST" / "raw"
    names = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
             "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")
    return {name: sha(raw / name) for name in names}


def prepare() -> None:
    require_gpu()
    out = ROOT / "preparation"
    if out.exists():
        raise FileExistsError(f"Preparation already exists: {out}")
    out.mkdir(parents=True)
    try:
        train = MNIST(DATA, train=True, download=False)
        test = MNIST(DATA, train=False, download=False)
        if len(train) != 60000 or len(test) != 10000:
            raise AssertionError("Official MNIST row counts differ")
        receipt = {"state": "passed", "train": len(train), "test": len(test),
                   "raw_sha256": data_files(), "sources": sources(),
                   "torch": torch.__version__, "torchvision": __import__("torchvision").__version__,
                   "cuda_name": torch.cuda.get_device_name(0)}
        put_json(out / "receipt.json", receipt)
    except BaseException:
        put_json(out / "failure.json", {"state": "failed", "traceback": traceback.format_exc()})
        raise


def prepared() -> dict:
    receipt = json.loads((ROOT / "preparation" / "receipt.json").read_text(encoding="utf-8"))
    if receipt["state"] != "passed" or receipt["raw_sha256"] != data_files():
        raise AssertionError("MNIST preparation receipt or raw hashes changed")
    if receipt["sources"] != sources():
        raise AssertionError("Registered EWC source changed after preparation")
    return receipt


def permuted(train: MNIST, seed: int, device: torch.device) -> tuple:
    gen = torch.Generator().manual_seed(seed)
    pa = torch.randperm(784, generator=gen).to(device)
    pb = torch.randperm(784, generator=gen).to(device)
    x = train.data.reshape(-1, 784).to(device=device, dtype=torch.float32).div_(255)
    y = train.targets.to(device=device, dtype=torch.long)
    return x[:, pa].contiguous(), x[:, pb].contiguous(), y, pa, pb


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    correct = 0
    for start in range(0, len(y), 1024):
        correct += int((model(x[start:start + 1024]).argmax(1) == y[start:start + 1024]).sum())
    return correct / len(y)


def train_task(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
               seed: int, ewc: EWC | None, checkpoints: Path,
               eval_sets: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> list:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rng = torch.Generator().manual_seed(seed)
    trace = []
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(y), generator=rng)
        loss_sum = 0.0
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH].to(x.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            loss = F.cross_entropy(logits, y[idx])
            if ewc is not None:
                loss = loss + ewc.extra_loss(model, x[idx], y[idx])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite EWC training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(idx)
        entry = {"epoch": epoch + 1, "mean_objective": loss_sum / len(y),
                 "accuracy": [accuracy(model, vx, vy) for vx, vy in eval_sets]}
        trace.append(entry)
        print(f"epoch {epoch + 1}/{EPOCHS}: {entry}", flush=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "trace": trace}, checkpoints / "final.pt")
    return trace


def consolidate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, seed: int) -> EWC:
    ewc = EWC(model, lam=0.0, device=x.device, fisher_samples=FISHER_SAMPLES,
              fisher_batch_size=FISHER_BATCH, seed=seed, decay=1.0)
    ewc.on_experience_end(model, torch.arange(len(y)), x, y)
    if len(ewc.fisher_diagnostics) != 1 or not ewc.fisher_diagnostics[0]["finite"]:
        raise AssertionError("Fisher diagnostic failed")
    return ewc


def run_seed(seed: int, phase: str, rates: tuple[float, ...],
             train_rows: torch.Tensor | None, eval_rows: torch.Tensor | None,
             use_official_test: bool) -> list:
    device = require_gpu()
    seed_all(seed)
    train = MNIST(DATA, train=True, download=False)
    train_a, train_b, y, pa, pb = permuted(train, seed, device)
    if use_official_test:
        test = MNIST(DATA, train=False, download=False)
        tx = test.data.reshape(-1, 784).to(device=device, dtype=torch.float32).div_(255)
        ty = test.targets.to(device=device, dtype=torch.long)
        eval_a, eval_b = tx[:, pa].contiguous(), tx[:, pb].contiguous()
        fit = torch.arange(len(y))
    else:
        assert train_rows is not None and eval_rows is not None
        fit = train_rows
        eval_a, eval_b, ty = train_a[eval_rows], train_b[eval_rows], y[eval_rows]
    xa, xb, yf = train_a[fit], train_b[fit], y[fit]
    directory = ROOT / phase / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    put_json(directory / "permutations.json", {"seed": seed,
             "a_sha256": hashlib.sha256(pa.cpu().numpy().tobytes()).hexdigest(),
             "b_sha256": hashlib.sha256(pb.cpu().numpy().tobytes()).hexdigest()})
    model_a = MLP().to(device)
    a_trace = train_task(model_a, xa, yf, seed + 1000, None, directory / "A",
                         ((eval_a, ty), (eval_b, ty)))
    before_a = accuracy(model_a, eval_a, ty)
    fisher = consolidate(model_a, xa, yf, seed + 2000)
    results = []
    for rate in rates:
        branch = MLP().to(device)
        branch.load_state_dict(copy.deepcopy(model_a.state_dict()))
        # Every B arm uses the same A state, sample order and optimizer reset.
        branch_ewc = None if rate == 0 else copy.deepcopy(fisher)
        if branch_ewc is not None:
            branch_ewc.lam = rate
        label = f"lambda_{rate:g}"
        trace = train_task(branch, xb, yf, seed + 3000, branch_ewc,
                           directory / label, ((eval_a, ty), (eval_b, ty)))
        after_a, after_b = trace[-1]["accuracy"]
        row = {"phase": phase, "seed": seed, "lambda": rate,
               "A_before_B": before_a, "A_after_B": after_a,
               "B_after_B": after_b, "A_forgetting": before_a - after_a,
               "A_trace": a_trace, "B_trace": trace,
               "fisher": fisher.fisher_diagnostics,
               "checkpoint_sha256": sha(directory / label / "final.pt")}
        put_json(directory / f"{label}.json", row)
        results.append(row)
    return results


def development() -> None:
    prepared()
    require_gpu()
    out = ROOT / "development"
    if out.exists():
        raise FileExistsError(f"Development already exists: {out}")
    out.mkdir(parents=True)
    try:
        gen = torch.Generator().manual_seed(20261208)
        shuffle = torch.randperm(60000, generator=gen)
        fit, validation = shuffle[:50000], shuffle[50000:]
        put_json(out / "split.json", {"fit_sha256": hashlib.sha256(fit.numpy().tobytes()).hexdigest(),
                 "validation_sha256": hashlib.sha256(validation.numpy().tobytes()).hexdigest(),
                 "fit_count": len(fit), "validation_count": len(validation)})
        rows = run_seed(DEV_SEED, "development", GRID, fit, validation, False)
        selected = max(rows, key=lambda r: ((r["A_after_B"] + r["B_after_B"]) / 2,
                                             -r["lambda"]))
        put_json(out / "selection.json", {"state": "passed", "selected_lambda": selected["lambda"],
                 "criterion": "max mean final A/B validation accuracy, tie smaller lambda",
                 "rows": [{k: r[k] for k in ("lambda", "A_before_B", "A_after_B", "B_after_B")}
                          for r in rows], "sources": sources(), "data_sha256": data_files()})
    except BaseException:
        put_json(out / "failure.json", {"state": "failed", "traceback": traceback.format_exc()})
        raise


def final() -> None:
    prepared()
    require_gpu()
    choice = json.loads((ROOT / "development" / "selection.json").read_text(encoding="utf-8"))
    if choice["state"] != "passed" or choice["sources"] != sources() or choice["data_sha256"] != data_files():
        raise AssertionError("Development selection/source/data changed")
    selected = float(choice["selected_lambda"])
    if selected not in GRID:
        raise AssertionError("Unregistered EWC coefficient")
    out = ROOT / "final"
    if out.exists():
        raise FileExistsError(f"Final already exists: {out}")
    out.mkdir(parents=True)
    try:
        all_rows = []
        for seed in FINAL_SEEDS:
            all_rows.extend(run_seed(seed, "final", (0.0,) if selected == 0 else (0.0, selected),
                                     None, None, True))
        put_json(out / "runs.json", {"state": "passed", "selected_lambda": selected,
                 "rows": [{k: r[k] for k in ("seed", "lambda", "A_before_B", "A_after_B",
                                             "B_after_B", "A_forgetting", "checkpoint_sha256")}
                          for r in all_rows], "sources": sources(), "data_sha256": data_files()})
    except BaseException:
        put_json(out / "failure.json", {"state": "failed", "traceback": traceback.format_exc()})
        raise


def analyze() -> None:
    require_gpu()  # Keep all inferential computation in the isolated workspace.
    run = json.loads((ROOT / "final" / "runs.json").read_text(encoding="utf-8"))
    if run["state"] != "passed" or run["sources"] != sources() or run["data_sha256"] != data_files():
        raise AssertionError("Final source/data receipt changed")
    selected = float(run["selected_lambda"])
    by_seed = []
    for seed in FINAL_SEEDS:
        naive = next(r for r in run["rows"] if r["seed"] == seed and r["lambda"] == 0)
        ewc = next(r for r in run["rows"] if r["seed"] == seed and r["lambda"] == selected)
        for row in (naive, ewc):
            file = ROOT / "final" / f"seed_{seed}" / f"lambda_{row['lambda']:g}" / "final.pt"
            if sha(file) != row["checkpoint_sha256"]:
                raise AssertionError(f"Checkpoint changed: {file}")
        by_seed.append({"seed": seed, "naive_A": naive["A_after_B"],
                        "ewc_A": ewc["A_after_B"], "ewc_B": ewc["B_after_B"],
                        "A_retention_difference": ewc["A_after_B"] - naive["A_after_B"]})
    differences = [r["A_retention_difference"] for r in by_seed]
    b_accuracy = [r["ewc_B"] for r in by_seed]
    passed = (selected > 0 and all(np.isfinite(differences + b_accuracy))
              and float(np.mean(b_accuracy)) >= .90
              and float(np.mean(differences)) >= .03
              and sum(d > 0 for d in differences) >= 2)
    result = {"state": "passed", "pattern_gate_passed": bool(passed),
              "selected_lambda": selected, "seed_rows": by_seed,
              "mean_EWC_B_accuracy": float(np.mean(b_accuracy)),
              "mean_A_retention_difference": float(np.mean(differences)),
              "gate": "lambda>0, finite, mean B>=.90, mean A difference>=.03, >=2/3 positive",
              "interpretation": "qualitative published-pattern check, not exact numerical reproduction; does not validate old CORe50 ranking"}
    out = ROOT / "analysis"
    if out.exists():
        raise FileExistsError(f"Analysis already exists: {out}")
    put_json(out / "result.json", result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "development", "final", "analyze"))
    args = parser.parse_args()
    {"prepare": prepare, "development": development,
     "final": final, "analyze": analyze}[args.phase]()


if __name__ == "__main__":
    main()
