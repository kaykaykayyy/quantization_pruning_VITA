import json
import io
import logging
import os
import time
import types
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from experiments import VITA_CONFIG_DIR
from flare.factory import get_policy_class
from flare.runners.policy_evaluator import PolicyEvaluator
from flare.utils.dataset_utils import create_dataset_stats
from flare.utils.eval import create_eval_env, eval_policy
from flare.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def percentile_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": int(values.size),
    }


def timed_generate_actions(policy, device_type):
    original = policy.generate_actions
    timings = []

    def wrapped(self, batch):
        if device_type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        output = original(batch)
        if device_type == "cuda":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000.0)
        return output

    policy.generate_actions = types.MethodType(wrapped, policy)
    return timings


def cast_select_action_inputs(policy, dtype):
    original = policy.select_action

    def wrapped(self, batch):
        batch = {
            key: value.to(dtype=dtype) if isinstance(value, torch.Tensor) and value.is_floating_point() else value
            for key, value in batch.items()
        }
        return original(batch)

    policy.select_action = types.MethodType(wrapped, policy)


def parameter_bytes(module):
    return sum(p.numel() * p.element_size() for p in module.parameters())


def serialized_state_bytes(module):
    buffer = io.BytesIO()
    torch.save(module.state_dict(), buffer)
    return buffer.tell()


@hydra.main(config_path=str(VITA_CONFIG_DIR), config_name="default_policy", version_base="1.3")
def main(cfg: DictConfig):
    setup_logging(save_dir=cfg.log_dir, log_file="quantized_eval.log", debug=cfg.debug)
    mode = os.environ["VITA_QUANT_MODE"].lower()
    if mode not in {"fp16", "int8"}:
        raise ValueError(f"Unsupported VITA_QUANT_MODE={mode}")

    checkpoint_path = Path(cfg.checkpoint_path)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, stats = create_dataset_stats(cfg)
    policy = get_policy_class(cfg.policy.name)(cfg, stats)
    linear_params = sum(
        sum(p.numel() for p in module.parameters())
        for module in policy.modules()
        if isinstance(module, nn.Linear)
    )

    device = "cuda:0" if mode == "fp16" else "cpu"
    evaluator = PolicyEvaluator(cfg, policy, device=device, val_dataloader=None, eval_env=None)
    checkpoint_step = evaluator.load_checkpoint(checkpoint_path)
    if evaluator.ema is not None:
        evaluator.ema.copy_to(policy.parameters())
        logger.info("Using EMA weights")

    original_fp32_bytes = parameter_bytes(policy)
    quantization = {}
    if mode == "fp16":
        if os.environ.get("VITA_DISABLE_CUDNN", "").lower() in {"1", "true", "yes"}:
            torch.backends.cudnn.enabled = False
        policy.half()
        cast_select_action_inputs(policy, torch.float16)
        quantization = {
            "method": "runtime FP16 cast",
            "backend": "CUDA",
            "quantized_module_types": ["all floating-point parameters and buffers"],
        }
    else:
        torch.backends.quantized.engine = "fbgemm"
        policy = torch.ao.quantization.quantize_dynamic(
            policy,
            {nn.Linear},
            dtype=torch.qint8,
            inplace=False,
        )
        quantization = {
            "method": "post-training dynamic INT8",
            "backend": "CPU fbgemm",
            "quantized_module_types": ["torch.nn.Linear"],
            "note": "CNN convolutions and unsupported operations remain FP32",
        }

    policy.eval()
    policy.reset()
    eval_env = create_eval_env(
        cfg.val.eval_n_envs,
        cfg.task.env_package,
        cfg.task.env_name,
        cfg.task.env_kwargs,
    )
    timings = timed_generate_actions(policy, "cuda" if mode == "fp16" else "cpu")

    if mode == "fp16":
        torch.cuda.reset_peak_memory_stats()
    metrics = eval_policy(
        eval_env,
        policy,
        cfg.val.eval_n_episodes,
        max_episodes_rendered=0,
        start_seed=cfg.seed,
    )["aggregated"]

    memory = {}
    if mode == "fp16":
        memory = {
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
    else:
        try:
            import resource
            memory = {"max_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
        except Exception:
            memory = {}

    payload = {
        "task": cfg.task.name,
        "mode": mode,
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "source_checkpoint_unchanged": True,
        "episodes": cfg.val.eval_n_episodes,
        "seed_start": cfg.seed,
        "evaluation": metrics,
        "generation_latency": percentile_stats(timings),
        "model_storage": {
            "source_fp32_parameter_bytes": int(original_fp32_bytes),
            "runtime_parameter_bytes": int(parameter_bytes(policy)),
            "runtime_serialized_state_bytes": int(serialized_state_bytes(policy)),
        },
        "linear_parameters_targeted": int(linear_params),
        "quantization": quantization,
        "memory": memory,
    }
    result_path = output_dir / f"{mode}_100ep_results.json"
    result_path.write_text(json.dumps(payload, indent=2))
    logger.info("QUANTIZED_RESULTS %s", json.dumps(payload))
    logger.info("Saved quantized evaluation to %s", result_path)
    eval_env.close()


if __name__ == "__main__":
    main()
