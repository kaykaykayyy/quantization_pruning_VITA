import json
import logging
import os
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from fvcore.nn import FlopCountAnalysis
from omegaconf import DictConfig, OmegaConf

from experiments import VITA_CONFIG_DIR
from flare.factory import get_policy_class
from flare.runners.policy_evaluator import PolicyEvaluator
from flare.utils.dataset_utils import create_dataloader, create_dataset, create_dataset_stats
from flare.utils.eval import create_eval_env, eval_policy
from flare.utils.logger import setup_logging
from flare.utils.policy_utils import preprocess_observation

logger = logging.getLogger(__name__)


def _params(module):
    return sum(p.numel() for p in module.parameters())


def _stats_ms(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "samples": int(values.size),
    }


def _cuda_time(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    value = fn()
    end.record()
    torch.cuda.synchronize()
    return value, float(start.elapsed_time(end))


def _safe_flops(module, inputs):
    try:
        analysis = FlopCountAnalysis(module, inputs)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        return int(analysis.total())
    except Exception as exc:
        logger.warning("FLOP analysis failed for %s: %s", type(module).__name__, exc)
        return None


def _prepare_batch(policy, observation, device):
    observation = preprocess_observation(observation)
    observation = {key: value.to(device) for key, value in observation.items()}
    batch = {
        key: value.unsqueeze(1)
        for key, value in observation.items()
        if key in policy.config.task.image_keys + [policy.config.task.state_key]
    }
    return policy.normalize_inputs(batch)


def profile_model(policy, batch, warmup=20, iterations=200):
    policy.eval()
    original_steps = policy.num_sampling_steps

    with torch.inference_mode():
        for _ in range(warmup):
            policy.generate_actions(batch)
        torch.cuda.synchronize()

        component_times = {"visual_encoder_cnn": [], "flow_network_mlp": [], "action_decoder": [], "end_to_end": []}
        for _ in range(iterations):
            total_start = torch.cuda.Event(enable_timing=True)
            total_end = torch.cuda.Event(enable_timing=True)
            total_start.record()

            obs_features, cnn_ms = _cuda_time(lambda: policy.observer(batch))
            obs_latents = policy.obs_encoder(obs_features)
            action_latents, flow_ms = _cuda_time(
                lambda: policy.FM.sample(
                    policy.flow_net,
                    (obs_latents.shape[0], policy.latent_dim),
                    obs_latents.device,
                    policy.num_sampling_steps,
                    start=obs_latents,
                    return_traces=False,
                )
            )
            _, decoder_ms = _cuda_time(lambda: policy.action_decoder(action_latents))

            total_end.record()
            torch.cuda.synchronize()
            component_times["visual_encoder_cnn"].append(cnn_ms)
            component_times["flow_network_mlp"].append(flow_ms)
            component_times["action_decoder"].append(decoder_ms)
            component_times["end_to_end"].append(float(total_start.elapsed_time(total_end)))

        ode_sweep = {}
        for steps in (1, 2, 4, 6, 8):
            policy.num_sampling_steps = steps
            policy.FM.num_sampling_steps = steps
            for _ in range(5):
                policy.generate_actions(batch)
            times = []
            for _ in range(50):
                _, elapsed = _cuda_time(lambda: policy.generate_actions(batch))
                times.append(elapsed)
            ode_sweep[str(steps)] = _stats_ms(times)

        policy.num_sampling_steps = original_steps
        policy.FM.num_sampling_steps = original_steps

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        baseline_allocated = torch.cuda.memory_allocated()
        baseline_reserved = torch.cuda.memory_reserved()
        policy.generate_actions(batch)
        torch.cuda.synchronize()
        memory = {
            "baseline_allocated_bytes": int(baseline_allocated),
            "baseline_reserved_bytes": int(baseline_reserved),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "incremental_peak_allocated_bytes": int(torch.cuda.max_memory_allocated() - baseline_allocated),
        }

        obs_features = policy.observer(batch)
        obs_latents = policy.obs_encoder(obs_features)
        sample_t = torch.zeros(obs_latents.shape[0], device=obs_latents.device)
        action_latents = policy.FM.sample(
            policy.flow_net,
            (obs_latents.shape[0], policy.latent_dim),
            obs_latents.device,
            original_steps,
            start=obs_latents,
        )
        cnn_flops = _safe_flops(policy.observer, (batch,))
        flow_flops_per_step = _safe_flops(policy.flow_net, (obs_latents, sample_t))
        decoder_flops = _safe_flops(policy.action_decoder, (action_latents,))

    component_params = {
        "visual_encoder_cnn": _params(policy.observer),
        "flow_network_mlp": _params(policy.flow_net),
        "action_decoder": _params(policy.action_decoder),
    }
    total_params = _params(policy)
    profiled_params = sum(component_params.values())
    model_bytes = sum(p.numel() * p.element_size() for p in policy.parameters())

    latency = {name: _stats_ms(values) for name, values in component_times.items()}
    mean_total = latency["end_to_end"]["mean_ms"]
    for name in ("visual_encoder_cnn", "flow_network_mlp", "action_decoder"):
        latency[name]["mean_runtime_share_pct"] = 100.0 * latency[name]["mean_ms"] / mean_total

    flops = {
        "visual_encoder_cnn": cnn_flops,
        "flow_network_mlp_per_ode_step": flow_flops_per_step,
        "flow_network_mlp_total": None if flow_flops_per_step is None else flow_flops_per_step * original_steps,
        "action_decoder": decoder_flops,
    }
    known = [x for x in (cnn_flops, decoder_flops, None if flow_flops_per_step is None else flow_flops_per_step * original_steps) if x is not None]
    flops["profiled_total"] = sum(known) if known else None

    return {
        "precision": "float32",
        "ode_steps": original_steps,
        "parameters": {
            "total": total_params,
            **component_params,
            "other": total_params - profiled_params,
        },
        "model_parameter_bytes": int(model_bytes),
        "latency": latency,
        "ode_step_latency_sweep": ode_sweep,
        "flops": flops,
        "memory": memory,
    }


@hydra.main(config_path=str(VITA_CONFIG_DIR), config_name="default_policy", version_base="1.3")
def main(cfg: DictConfig):
    setup_logging(save_dir=cfg.log_dir, log_file="profile.log", debug=cfg.debug)
    if os.environ.get("VITA_DISABLE_CUDNN", "").lower() in {"1", "true", "yes"}:
        torch.backends.cudnn.enabled = False
        logger.warning("cuDNN disabled by VITA_DISABLE_CUDNN")

    checkpoint_path = Path(cfg.checkpoint_path)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "profile_config.yaml")

    dataset_meta, stats = create_dataset_stats(cfg)
    policy = get_policy_class(cfg.policy.name)(cfg, stats)
    val_episodes = list(range(dataset_meta.num_episodes - cfg.val.num_episodes, dataset_meta.num_episodes))
    val_dataset = create_dataset(policy, cfg, val_episodes)
    val_dataloader = create_dataloader(val_dataset, cfg, is_training=False)
    eval_env = create_eval_env(cfg.val.eval_n_envs, cfg.task.env_package, cfg.task.env_name, cfg.task.env_kwargs)

    evaluator = PolicyEvaluator(cfg, policy, device=cfg.device, val_dataloader=val_dataloader, eval_env=eval_env)
    checkpoint_step = evaluator.load_checkpoint(checkpoint_path)
    if evaluator.ema is not None:
        evaluator.ema.copy_to(policy.parameters())
        logger.info("Using EMA weights for rollout and profiling")

    policy.eval()
    offline_metrics = evaluator.validate_offline()
    online_metrics = eval_policy(
        eval_env,
        policy,
        cfg.val.eval_n_episodes,
        videos_dir=output_dir / "videos",
        max_episodes_rendered=cfg.val.num_viz_videos,
        start_seed=cfg.seed,
    )

    observation, _ = eval_env.reset(seed=[cfg.seed + i for i in range(cfg.val.eval_n_envs)])
    batch = _prepare_batch(policy, observation, cfg.device)
    profile = profile_model(policy, batch[:1] if isinstance(batch, torch.Tensor) else {k: v[:1] for k, v in batch.items()})

    result = {
        "task": cfg.task.name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "evaluation": {
            "episodes": cfg.val.eval_n_episodes,
            "online": online_metrics["aggregated"],
            "offline": offline_metrics,
        },
        "profile": profile,
    }
    result_path = output_dir / "profile_results.json"
    result_path.write_text(json.dumps(result, indent=2))
    logger.info("PROFILE_RESULTS %s", json.dumps(result))
    logger.info("Saved profile results to %s", result_path)
    eval_env.close()


if __name__ == "__main__":
    main()
