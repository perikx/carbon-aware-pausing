"""Small real PyTorch workload with an explicit, strictly validated state contract."""
from __future__ import annotations
import copy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import platform
import random
import sys
from typing import Any
import torch
from torch import nn
from .storage import digest


@dataclass(frozen=True)
class Config:
    seed: int = 17
    steps: int = 32
    batch_size: int = 6
    device: str = "cpu"

    def __post_init__(self):
        for field in (self.seed, self.steps, self.batch_size):
            if type(field) is not int:
                raise ValueError("integer seed, steps and batch_size required")
        if not 0 <= self.seed < 2**31 or not 1 <= self.steps <= 10000:
            raise ValueError("seed/steps out of range")
        if not 2 <= self.batch_size <= 48 or self.device not in ("cpu", "cuda"):
            raise ValueError("unsupported batch_size/device")


def code_id() -> str:
    root = Path(__file__).parent
    return digest(b"".join(p.name.encode() + p.read_bytes() for p in sorted(root.glob("*.py"))))


def environment(config: Config) -> dict:
    return {"torch": str(torch.__version__), "python": platform.python_version(),
            "device": config.device, "threads": 1, "deterministic": True,
            "cuda": torch.version.cuda if config.device == "cuda" else None,
            "byteorder": sys.byteorder,
            "cuda_rng_devices": torch.cuda.device_count() if config.device == "cuda" else 0}


def to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_cpu(v) for v in value)
    return copy.deepcopy(value)


def equal(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.cpu(), b.cpu()))
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def make_workload(config: Config) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Private CPU RNG only; shared by training and contract validation."""
    generator = torch.Generator(device="cpu").manual_seed(config.seed + 100)
    x = torch.randn(48, 8, generator=generator, device="cpu", dtype=torch.float32)
    y = torch.randint(0, 3, (48,), generator=generator, device="cpu", dtype=torch.int64)
    count = math.ceil(config.steps * config.batch_size / 48)
    plan = torch.cat([torch.randperm(48, generator=generator, device="cpu") for _ in range(count)])
    return x, y, plan


def make_model(device: str = "cpu") -> nn.Sequential:
    """Meta construction exposes the schema without allocating training tensors."""
    return nn.Sequential(nn.Linear(8, 16, device=device, dtype=torch.float32),
                         nn.BatchNorm1d(16, device=device, dtype=torch.float32), nn.ReLU(),
                         nn.Dropout(0.25), nn.Linear(16, 3, device=device, dtype=torch.float32))


def make_optimizers(model: nn.Module):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)
    return optimizer, scheduler


class Trainer:
    def __init__(self, config: Config):
        self.config = config
        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no CPU fallback")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if config.device == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        x, y, self.plan = make_workload(config)
        self.x, self.y = x.to(config.device), y.to(config.device)
        self.model = make_model().to(config.device)
        self.optimizer, self.scheduler = make_optimizers(self.model)
        self.step = 0
        from .validation import make_contract
        self.contract = make_contract(config, expected_environment=environment(config))
        self.initial_groups = copy.deepcopy(self.optimizer.state_dict()["param_groups"])
        self.initial_scheduler = copy.deepcopy(self.scheduler.state_dict())

    def update(self) -> dict:
        if self.step >= self.config.steps:
            raise ValueError("training is already complete")
        start = self.step * self.config.batch_size
        ids = self.plan[start:start + self.config.batch_size]
        device_ids = ids.to(self.config.device)
        self.optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(
            self.model(self.x[device_ids]) * (0.95 + 0.1 * random.random()), self.y[device_ids])
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        if self.config.device == "cuda":
            torch.cuda.synchronize()
        self.step += 1
        return {"step": self.step, "positions": list(range(start, start + len(ids))),
                "sample_ids": ids.tolist(), "loss": loss.item(),
                "lr": self.optimizer.param_groups[0]["lr"]}

    def snapshot(self) -> dict:
        return to_cpu({"contract": self.contract, "step": self.step,
                       "cursor": self.step * self.config.batch_size, "plan": self.plan,
                       "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                       "scheduler": self.scheduler.state_dict(), "python_rng": random.getstate(),
                       "torch_rng": torch.get_rng_state(),
                       "cuda_rng": torch.cuda.get_rng_state_all() if self.config.device == "cuda" else []})

    def validate(self, state: dict, *, expected_contract: dict | None = None,
                 require_final: bool = False) -> None:
        """Same CPU-only validator used by the controller, with no RNG mutation."""
        from .validation import validate_state
        validate_state(state, self.config,
                       self.contract if expected_contract is None else expected_contract,
                       require_final=require_final)

    def restore(self, state: dict) -> None:
        self.validate(state)
        state = to_cpu(state)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step = state["step"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if self.config.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
