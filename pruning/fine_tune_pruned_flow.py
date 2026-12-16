"""Fine-tune a structurally pruned VITA policy and reproduce pruning metrics."""
import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import VITA_CONFIG_DIR
from flare.factory import get_policy_class
from flare.utils.dataset_utils import create_dataloader, create_dataset, create_dataset_stats
from flare.utils.eval import create_eval_env, eval_policy
from flare.utils.logger import setup_logging
from pruning.eval_structured_flow_pruning import count_parameters, prepare_batch, profile_latency

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["pusht", "robomimic_square", "robomimic_can"])
    parser.add_argument("--pruning-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--eval-envs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def resize_flow_layers(policy, manifest):
    layers = manifest["layers"]
    if len(layers) != len(policy.flow_net.layers):
        raise ValueError(f"Manifest has {len(layers)} layers; model has {len(policy.flow_net.layers)}")
    for index, (block, layer_info) in enumerate(zip(policy.flow_net.layers, layers)):
        if layer_info["layer"] != index:
            raise ValueError(f"Expected manifest layer {index}, got {layer_info['layer']}")
        width = int(layer_info["kept_hidden_neurons"])
        old_fc1, old_fc2 = block.mlp.fc1, block.mlp.fc2
        block.mlp.fc1 = nn.Linear(old_fc1.in_features, width, bias=old_fc1.bias is not None)
        block.mlp.fc2 = nn.Linear(width, old_fc2.out_features, bias=old_fc2.bias is not None)


def build_config(args, output_dir, total_steps_placeholder=1):
    overrides = [
        "policy=vita", f"task={args.task}", f"base_dir={ROOT}", f"output_dir={output_dir}",
        f"log_dir={output_dir / 'logs'}", f"checkpoint_dir={output_dir}",
        f"eval_dir={output_dir / 'eval'}", f"val_dir={output_dir / 'val'}", f"seed={args.seed}",
        f"train.steps={total_steps_placeholder}", f"train.batch_size={args.batch_size}",
        f"train.num_workers={args.num_workers}", f"val.eval_n_episodes={args.episodes}",
        f"val.eval_n_envs={args.eval_envs}", "val.val_online_freq=0", "val.val_offline_freq=0",
        "train.save_freq=0", "train.save_best=false", "wandb.enable=false",
    ]
    with initialize_config_dir(config_dir=str(VITA_CONFIG_DIR), version_base="1.3"):
        return compose(config_name="default_policy", overrides=overrides)


def train_epochs(policy, dataloader, epochs, device):
    total_steps = epochs * len(dataloader)
    optimizer = policy.get_optimizer()
    scheduler = policy.get_scheduler(optimizer, total_steps)
    ema = policy.get_ema()
    history = []
    global_step = 0
    for epoch in range(1, epochs + 1):
        policy.train()
        loss_sum = 0.0
        samples = 0
        started = time.perf_counter()
        for batch in dataloader:
            batch = {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                     for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, _ = policy(batch)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), policy.config.train.grad_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.step(policy.parameters())
            batch_size = next(value for value in batch.values() if isinstance(value, torch.Tensor)).shape[0]
            loss_sum += float(loss.detach()) * batch_size
            samples += batch_size
            global_step += 1
        record = {"epoch": epoch, "steps": global_step, "samples": samples,
                  "mean_loss": loss_sum / samples, "last_grad_norm": float(grad_norm),
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  "elapsed_seconds": time.perf_counter() - started}
        history.append(record)
        logger.info("Epoch %d/%d: %s", epoch, epochs, record)
    return optimizer, scheduler, ema, history, total_steps


def save_weights(policy, path):
    save_file({key: value.detach().cpu().contiguous() for key, value in policy.state_dict().items()}, str(path))


def main():
    args = parse_args()
    pruning_dir = args.pruning_dir.resolve()
    output_dir = pruning_dir / "fine_tuned"
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(save_dir=output_dir / "logs", log_file="fine_tune.log", debug=False)
    if os.environ.get("VITA_DISABLE_CUDNN", "").lower() in {"1", "true", "yes"}:
        torch.backends.cudnn.enabled = False
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    manifest_path = pruning_dir / "pruning_manifest.json"
    weights_path = pruning_dir / "pruned_model.safetensors"
    manifest = json.loads(manifest_path.read_text())
    cfg = build_config(args, output_dir)
    dataset_meta, stats = create_dataset_stats(cfg)
    policy = get_policy_class(cfg.policy.name)(cfg, stats)
    resize_flow_layers(policy, manifest)
    state = load_file(str(weights_path), device="cpu")
    policy.load_state_dict(state, strict=True)
    policy.to(cfg.device)

    total_episodes = dataset_meta.num_episodes
    train_episodes = list(range(total_episodes - cfg.val.num_episodes)) if cfg.val.num_episodes else None
    train_dataset = create_dataset(policy, cfg, train_episodes)
    train_dataloader = create_dataloader(train_dataset, cfg, is_training=True)
    optimizer, scheduler, ema, history, total_steps = train_epochs(
        policy, train_dataloader, args.epochs, cfg.device)

    raw_path = output_dir / "model_raw.safetensors"
    save_weights(policy, raw_path)
    if ema is not None:
        ema.store(policy.parameters()); ema.copy_to(policy.parameters())
    ema_path = output_dir / "model.safetensors"
    save_weights(policy, ema_path)
    torch.save({"optimizer": optimizer.state_dict(),
                "lr_scheduler": scheduler.state_dict() if scheduler else None,
                "ema": ema.state_dict() if ema else None, "step": total_steps,
                "epochs": args.epochs}, output_dir / "training_state.pt")
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    OmegaConf.save(cfg, output_dir / "fine_tune_config.yaml")

    env = create_eval_env(args.eval_envs, cfg.task.env_package, cfg.task.env_name, cfg.task.env_kwargs)
    policy.eval(); policy.reset()
    evaluation = eval_policy(env, policy, args.episodes, max_episodes_rendered=0,
                             start_seed=args.seed)["aggregated"]
    observation, _ = env.reset(seed=[args.seed + i for i in range(args.eval_envs)])
    batch = {key: value[:1] for key, value in prepare_batch(policy, observation, cfg.device).items()}
    latency = profile_latency(policy, batch)
    torch.cuda.reset_peak_memory_stats(); policy.generate_actions(batch); torch.cuda.synchronize()
    memory = {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
              "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
    env.close()

    source_results = json.loads((pruning_dir / "pruning_results.json").read_text())
    result = {
        "task": cfg.task.name, "method": manifest["method"], "prune_ratio": manifest["prune_ratio"],
        "epochs": args.epochs, "training_steps": total_steps, "training_samples_per_epoch": len(train_dataset),
        "seed_start": args.seed, "episodes": args.episodes, "evaluation_weights": "EMA",
        "source_pruned_model": str(weights_path), "source_checkpoint": source_results.get("checkpoint"),
        "parameters": {"fine_tuned_total": count_parameters(policy),
                       "fine_tuned_flow_network": count_parameters(policy.flow_net)},
        "evaluation": evaluation, "latency": latency, "memory": memory,
        "artifact": {"directory": str(output_dir), "ema_weights": str(ema_path),
                     "raw_weights": str(raw_path), "training_state": str(output_dir / "training_state.pt"),
                     "history": str(output_dir / "training_history.json")},
    }
    result_path = pruning_dir / "fine_tuned_results.json"
    result_path.write_text(json.dumps(result, indent=2))
    logger.info("FINE_TUNED_RESULTS %s", json.dumps(result))


if __name__ == "__main__":
    main()
