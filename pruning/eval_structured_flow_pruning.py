import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import VITA_CONFIG_DIR
from flare.factory import get_policy_class
from flare.runners.policy_evaluator import PolicyEvaluator
from flare.utils.dataset_utils import create_dataset_stats
from flare.utils.eval import create_eval_env, eval_policy
from flare.utils.logger import setup_logging
from flare.utils.policy_utils import preprocess_observation

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        required=True,
        choices=["pusht", "robomimic_square", "robomimic_can"],
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prune-ratio", required=True, type=float, choices=[0.10, 0.25, 0.50])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--eval-envs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def latency_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": int(values.size),
    }


def structured_prune_flow_mlp(policy, prune_ratio):
    manifests = []
    for layer_index, block in enumerate(policy.flow_net.layers):
        old_fc1 = block.mlp.fc1
        old_fc2 = block.mlp.fc2
        original_hidden = old_fc1.out_features
        keep_count = max(1, int(round(original_hidden * (1.0 - prune_ratio))))

        incoming = old_fc1.weight.detach().abs().sum(dim=1)
        if old_fc1.bias is not None:
            incoming = incoming + old_fc1.bias.detach().abs()
        outgoing = old_fc2.weight.detach().abs().sum(dim=0)
        incoming_normalized = incoming / incoming.mean().clamp_min(1e-12)
        outgoing_normalized = outgoing / outgoing.mean().clamp_min(1e-12)
        importance = incoming_normalized + outgoing_normalized
        keep_indices = torch.topk(importance, keep_count, largest=True, sorted=False).indices.sort().values

        new_fc1 = nn.Linear(
            old_fc1.in_features, keep_count, bias=old_fc1.bias is not None,
            device=old_fc1.weight.device, dtype=old_fc1.weight.dtype,
        )
        new_fc2 = nn.Linear(
            keep_count, old_fc2.out_features, bias=old_fc2.bias is not None,
            device=old_fc2.weight.device, dtype=old_fc2.weight.dtype,
        )
        with torch.no_grad():
            new_fc1.weight.copy_(old_fc1.weight[keep_indices])
            if old_fc1.bias is not None:
                new_fc1.bias.copy_(old_fc1.bias[keep_indices])
            new_fc2.weight.copy_(old_fc2.weight[:, keep_indices])
            if old_fc2.bias is not None:
                new_fc2.bias.copy_(old_fc2.bias)

        block.mlp.fc1 = new_fc1
        block.mlp.fc2 = new_fc2
        manifests.append({
            "layer": layer_index,
            "original_hidden_neurons": original_hidden,
            "kept_hidden_neurons": keep_count,
            "removed_hidden_neurons": original_hidden - keep_count,
            "kept_indices": keep_indices.cpu().tolist(),
            "importance": {
                "kept_min": float(importance[keep_indices].min().item()),
                "kept_mean": float(importance[keep_indices].mean().item()),
                "all_mean": float(importance.mean().item()),
                "all_max": float(importance.max().item()),
            },
        })
    return manifests


def prepare_batch(policy, observation, device):
    observation = preprocess_observation(observation)
    observation = {key: value.to(device) for key, value in observation.items()}
    batch = {
        key: value.unsqueeze(1)
        for key, value in observation.items()
        if key in policy.config.task.image_keys + [policy.config.task.state_key]
    }
    return policy.normalize_inputs(batch)


def profile_latency(policy, batch, warmup=20, iterations=200):
    for _ in range(warmup):
        policy.generate_actions(batch)
    torch.cuda.synchronize()
    timings = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        policy.generate_actions(batch)
        end.record()
        torch.cuda.synchronize()
        timings.append(float(start.elapsed_time(end)))
    return latency_stats(timings)


def build_config(args, output_dir):
    overrides = [
        "policy=vita",
        f"task={args.task}",
        f"base_dir={ROOT}",
        f"output_dir={output_dir}",
        f"log_dir={output_dir / 'logs'}",
        f"eval_dir={output_dir / 'eval'}",
        f"checkpoint_path={args.checkpoint}",
        f"seed={args.seed}",
        f"val.eval_n_episodes={args.episodes}",
        f"val.eval_n_envs={args.eval_envs}",
        "wandb.enable=false",
    ]
    with initialize_config_dir(config_dir=str(VITA_CONFIG_DIR), version_base="1.3"):
        return compose(config_name="default_policy", overrides=overrides)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_config(args, output_dir)
    setup_logging(save_dir=cfg.log_dir, log_file="pruning_eval.log", debug=False)
    if os.environ.get("VITA_DISABLE_CUDNN", "").lower() in {"1", "true", "yes"}:
        torch.backends.cudnn.enabled = False

    _, stats = create_dataset_stats(cfg)
    policy = get_policy_class(cfg.policy.name)(cfg, stats)
    evaluator = PolicyEvaluator(cfg, policy, device=cfg.device, val_dataloader=None, eval_env=None)
    checkpoint_step = evaluator.load_checkpoint(Path(args.checkpoint))
    if evaluator.ema is not None:
        evaluator.ema.copy_to(policy.parameters())
        logger.info("Using EMA weights before pruning")

    original_total_params = count_parameters(policy)
    original_flow_params = count_parameters(policy.flow_net)
    manifest = structured_prune_flow_mlp(policy, args.prune_ratio)
    pruned_total_params = count_parameters(policy)
    pruned_flow_params = count_parameters(policy.flow_net)

    state = {key: value.detach().cpu().contiguous() for key, value in policy.state_dict().items()}
    weights_path = output_dir / "pruned_model.safetensors"
    save_file(state, str(weights_path))
    pruning_manifest = {
        "method": "L1 structured hidden-neuron pruning",
        "target": "flow_net.layers[*].mlp hidden expansion neurons",
        "score": "normalized incoming fc1 L1 plus normalized outgoing fc2 L1",
        "prune_ratio": args.prune_ratio,
        "layers": manifest,
    }
    (output_dir / "pruning_manifest.json").write_text(json.dumps(pruning_manifest, indent=2))

    eval_env = create_eval_env(args.eval_envs, cfg.task.env_package, cfg.task.env_name, cfg.task.env_kwargs)
    policy.eval()
    policy.reset()
    online = eval_policy(
        eval_env, policy, args.episodes, max_episodes_rendered=0, start_seed=args.seed
    )["aggregated"]

    observation, _ = eval_env.reset(seed=[args.seed + i for i in range(args.eval_envs)])
    batch = prepare_batch(policy, observation, cfg.device)
    batch = {key: value[:1] for key, value in batch.items()}
    latency = profile_latency(policy, batch)
    torch.cuda.reset_peak_memory_stats()
    policy.generate_actions(batch)
    torch.cuda.synchronize()
    memory = {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }

    result = {
        "task": cfg.task.name,
        "checkpoint": args.checkpoint,
        "checkpoint_step": checkpoint_step,
        "source_checkpoint_unchanged": True,
        "episodes": args.episodes,
        "seed_start": args.seed,
        "pruning": pruning_manifest,
        "parameters": {
            "original_total": original_total_params,
            "pruned_total": pruned_total_params,
            "total_reduction_pct": 100.0 * (original_total_params - pruned_total_params) / original_total_params,
            "original_flow_network": original_flow_params,
            "pruned_flow_network": pruned_flow_params,
            "flow_reduction_pct": 100.0 * (original_flow_params - pruned_flow_params) / original_flow_params,
        },
        "artifact": {
            "weights": str(weights_path),
            "weights_bytes": weights_path.stat().st_size,
            "manifest": str(output_dir / 'pruning_manifest.json'),
        },
        "evaluation": online,
        "latency": latency,
        "memory": memory,
    }
    result_path = output_dir / "pruning_results.json"
    result_path.write_text(json.dumps(result, indent=2))
    logger.info("PRUNING_RESULTS %s", json.dumps(result))
    logger.info("Saved pruning results to %s", result_path)
    eval_env.close()


if __name__ == "__main__":
    main()
