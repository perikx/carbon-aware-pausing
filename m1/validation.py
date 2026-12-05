"""Versioned M1 state validation, without a Trainer or a CUDA runtime.

Trust comes from the run contract persisted BEFORE workers start. The checkpoint
is never used to derive its own expected config, code, environment or schema.
This is invariant validation, not proof that arbitrary finite weights were trained.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import math
import platform
import random
import sys

import torch

from .training import (Config, code_id, environment, equal, make_model,
                       make_optimizers, make_workload)

STATE_KEYS = {"contract", "step", "cursor", "plan", "model", "optimizer",
              "scheduler", "python_rng", "torch_rng", "cuda_rng"}
ENV_KEYS = {"torch", "python", "device", "threads", "deterministic", "cuda",
            "byteorder", "cuda_rng_devices"}
SUPPORTED_TORCH = "2.10.0"


def validate_contract(contract: dict, config: Config) -> None:
    """Validate a caller-supplied trusted deployment contract, not a payload."""
    if not isinstance(contract, dict) or set(contract) != {"schema", "config", "code", "environment"}:
        raise ValueError("missing or invalid expected run contract; start a fresh run")
    if type(contract["schema"]) is not int or contract["schema"] != 2:
        raise ValueError("unsupported run contract schema; legacy runs are not auto-upgraded")
    if not equal(contract["config"], asdict(config)) or contract["code"] != code_id():
        raise ValueError("expected run config/code differs from the deployed validator")
    env = contract["environment"]
    if not isinstance(env, dict) or set(env) != ENV_KEYS:
        raise ValueError("invalid expected runtime profile")
    if (not isinstance(env["torch"], str) or env["torch"].split("+")[0] != SUPPORTED_TORCH
            or str(torch.__version__).split("+")[0] != SUPPORTED_TORCH):
        raise ValueError("validator supports only the pinned PyTorch 2.10.0 state layout")
    if (env["python"] != platform.python_version() or env["device"] != config.device
            or type(env["threads"]) is not int or env["threads"] != 1
            or env["deterministic"] is not True or env["byteorder"] != sys.byteorder):
        raise ValueError("unsupported runtime profile for this validator")
    count = env["cuda_rng_devices"]
    if type(count) is not int or count != (1 if config.device == "cuda" else 0):
        raise ValueError("exactly one visible CUDA device is required for the GPU pilot")
    if config.device == "cpu":
        if env["cuda"] is not None:
            raise ValueError("CPU contract cannot declare CUDA execution")
    elif not isinstance(env["cuda"], str) or not env["cuda"]:
        raise ValueError("GPU contract requires a predeclared CUDA runtime version")


def make_contract(config: Config, *, expected_environment: dict | None = None) -> dict:
    """Freeze expected identity before dispatch. GPU callers supply a trusted profile.

    A CPU controller must not query its own CUDA device count to guess a worker's
    environment. A GPU runtime/build profile has to be supplied by the launcher.
    """
    if expected_environment is None:
        if config.device != "cpu":
            raise ValueError("GPU run requires an explicit trusted runtime profile before dispatch")
        expected_environment = environment(config)
    contract = {"schema": 2, "config": asdict(config), "code": code_id(),
                "environment": copy.deepcopy(expected_environment)}
    validate_contract(contract, config)
    return contract


def require_run_contract(run: dict) -> dict:
    """Never fill a missing expectation from a final or resume checkpoint."""
    try:
        config = Config(**run["config"])
        contract = run["expected_contract"]
        validate_contract(contract, config)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid persisted run contract: " + str(exc)) from exc
    return contract


def _tensor(value: object, shape: tuple, dtype: torch.dtype, name: str,
            *, finite: bool = True) -> torch.Tensor:
    if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
            or value.layout != torch.strided or value.shape != shape or value.dtype != dtype
            or value.requires_grad):
        raise ValueError("invalid CPU checkpoint tensor: " + name)
    if finite and not torch.isfinite(value).all().item():
        raise ValueError("nonfinite checkpoint tensor: " + name)
    return value


def _rng_states(state: dict, config: Config, expected: dict) -> None:
    py = state["python_rng"]
    if not isinstance(py, tuple) or len(py) != 3 or type(py[0]) is not int or py[0] != 3:
        raise ValueError("invalid Python RNG schema")
    words, gaussian = py[1:]
    if (not isinstance(words, tuple) or len(words) != 625
            or any(type(v) is not int or not 0 <= v < 2**32 for v in words[:-1])
            or type(words[-1]) is not int or not 0 <= words[-1] <= 624
            or (gaussian is not None and (type(gaussian) is not float or not math.isfinite(gaussian)))):
        raise ValueError("invalid Python RNG state")
    # Private generators only: do not touch global random or torch state.
    random.Random(0).setstate(py)
    generator = torch.Generator(device="cpu")
    rng = _tensor(state["torch_rng"], generator.get_state().shape, torch.uint8, "torch_rng")
    if not rng.is_contiguous():
        raise ValueError("CPU RNG must be contiguous")
    generator.set_state(rng)
    if generator.initial_seed() != config.seed:
        raise ValueError("CPU RNG seed differs from run contract")
    cuda = state["cuda_rng"]
    count = expected["environment"]["cuda_rng_devices"]
    if not isinstance(cuda, list) or len(cuda) != count:
        raise ValueError("CUDA RNG count differs from run contract")
    # Pinned PyTorch v2.10.0 CUDAGeneratorImpl::get_state/set_state:
    # 8 native-endian seed bytes + 8 Philox-offset bytes, offset % 4 == 0.
    # Only the modern 16-byte form emitted by this worker is accepted, not the
    # legacy 8-byte form. No torch.cuda query, generator or device allocation.
    for value in cuda:
        value = _tensor(value, (16,), torch.uint8, "cuda_rng")
        if not value.is_contiguous():
            raise ValueError("CUDA RNG must be contiguous")
        data = bytes(value.tolist())
        order = expected["environment"]["byteorder"]
        seed, offset = int.from_bytes(data[:8], order), int.from_bytes(data[8:], order)
        if seed != config.seed or offset % 4:
            raise ValueError("invalid CUDA RNG seed or Philox offset")


def validate_state(state: dict, config: Config, expected_contract: dict,
                   *, require_final: bool = False) -> None:
    """Validate every state component against trusted code/config/runtime metadata.

    Model/optimizer templates are meta tensors. Data order uses a private CPU
    generator. This function never constructs Trainer and never calls CUDA.
    """
    try:
        _validate_state(state, config, expected_contract, require_final=require_final)
    except (KeyError, TypeError, RuntimeError, OverflowError, AttributeError) as exc:
        # Malformed values must be an invalid-evidence result, not an unhandled
        # native RNG or container-schema exception in the controller.
        raise ValueError("invalid training state: " + str(exc)) from exc


def _validate_state(state: dict, config: Config, expected: dict, *, require_final: bool) -> None:
    validate_contract(expected, config)
    if not isinstance(state, dict) or set(state) != STATE_KEYS:
        raise ValueError("checkpoint state schema mismatch")
    if not equal(state["contract"], expected):
        raise ValueError("checkpoint differs from expected config/code/runtime contract")
    step = state["step"]
    if type(step) is not int or not 0 <= step <= config.steps:
        raise ValueError("invalid step")
    if require_final and step != config.steps:
        raise ValueError("final checkpoint is incomplete")
    if type(state["cursor"]) is not int or state["cursor"] != step * config.batch_size:
        raise ValueError("invalid data cursor")
    _, _, plan = make_workload(config)
    _tensor(state["plan"], plan.shape, plan.dtype, "plan")
    if not torch.equal(state["plan"], plan):
        raise ValueError("changed data order")
    template = make_model(device="meta")
    model, reference = state["model"], template.state_dict()
    if not isinstance(model, dict) or set(model) != set(reference):
        raise ValueError("model keys mismatch")
    for name, ref in reference.items():
        value = _tensor(model[name], ref.shape, ref.dtype, name)
        if name.endswith("running_var") and (value < 0).any().item():
            raise ValueError("negative BatchNorm variance")
        if name.endswith("num_batches_tracked") and value.item() != step:
            raise ValueError("BatchNorm counter mismatch")
    optimizer, scheduler = make_optimizers(template)
    groups = optimizer.state_dict()["param_groups"]
    lr = 0.01 * 0.5 ** (step // 8)
    for group in groups:
        group["lr"] = lr
    opt = state["optimizer"]
    if not isinstance(opt, dict) or set(opt) != {"state", "param_groups"}:
        raise ValueError("optimizer schema mismatch")
    if not equal(groups, opt["param_groups"]):
        raise ValueError("optimizer configuration or LR changed")
    ids = groups[0]["params"]
    slots = opt["state"]
    if (not isinstance(slots, dict) or any(type(k) is not int for k in slots)
            or set(slots) != (set(ids) if step else set())):
        raise ValueError("optimizer state IDs mismatch")
    for key, parameter in zip(ids, template.parameters()):
        if not step:
            break
        slot = slots[key]
        if not isinstance(slot, dict) or set(slot) != {"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"}:
            raise ValueError("AdamW state schema mismatch")
        counter = _tensor(slot["step"], (), torch.float32, "optimizer.step")
        if counter.item() != step:
            raise ValueError("optimizer step mismatch")
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = _tensor(slot[name], parameter.shape, parameter.dtype, name)
            if name != "exp_avg" and (value < 0).any().item():
                raise ValueError("negative AdamW second moment")
        if (slot["max_exp_avg_sq"] < slot["exp_avg_sq"]).any().item():
            raise ValueError("invalid AMSGrad maximum")
    scheduler_state = scheduler.state_dict()
    scheduler_state.update(last_epoch=step, _step_count=step + 1, _last_lr=[lr])
    if step and "_is_initial" in scheduler_state:
        scheduler_state["_is_initial"] = False
    if not equal(scheduler_state, state["scheduler"]):
        raise ValueError("scheduler configuration/history mismatch")
    _rng_states(state, config, expected)
