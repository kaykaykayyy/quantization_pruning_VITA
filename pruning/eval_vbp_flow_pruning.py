"""Variance-based structured pruning for the VITA flow-network MLPs.

Activation statistics are collected from the same seeded evaluation rollouts used
for the L1 baseline.  Each FlowNetLayer is pruned independently; removed
neurons' mean activation is folded into fc2.bias as in the VBP reference.
"""
import argparse, json, logging, os, sys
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
from pruning.eval_structured_flow_pruning import (count_parameters, latency_stats,
    prepare_batch, profile_latency)

logger = logging.getLogger(__name__)

class Welford:
    def __init__(self, width, device):
        self.count = 0
        self.mean = torch.zeros(width, dtype=torch.float64, device=device)
        self.m2 = torch.zeros(width, dtype=torch.float64, device=device)
    def update(self, values):
        values = values.detach().to(dtype=torch.float64).reshape(-1, self.mean.numel())
        n = values.shape[0]
        if not n: return
        bmean = values.mean(0)
        bvar = values.var(0, unbiased=False)
        total = self.count + n
        delta = bmean - self.mean
        self.mean += delta * (n / total)
        delta2 = bmean - self.mean
        self.m2 += bvar * n + delta2.square() * self.count * n / total
        self.count = total
    def finalize(self):
        if self.count < 2:
            return self.mean.float(), torch.zeros_like(self.mean, dtype=torch.float32), self.count
        return self.mean.float(), (self.m2 / (self.count - 1)).float(), self.count

def collect_stats(policy, eval_env, episodes, seed, device):
    stats = [Welford(block.mlp.fc1.out_features, device) for block in policy.flow_net.layers]
    hooks = []
    for stat, block in zip(stats, policy.flow_net.layers):
        hooks.append(block.mlp.act.register_forward_hook(lambda _m, _i, out, s=stat: s.update(out)))
    policy.eval(); policy.reset()
    # This calibration pass deliberately uses the established 42..141 seed sequence.
    eval_policy(eval_env, policy, episodes, max_episodes_rendered=0, start_seed=seed)
    for hook in hooks: hook.remove()
    return [stat.finalize() for stat in stats]

def save_activation_artifacts(stats, output_dir):
    """Persist calibration statistics and make reviewable per-layer plots."""
    artifact_dir = Path(output_dir) / "activation_stats"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = []
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    for layer, (mean, variance, sample_count) in enumerate(stats):
        mean_np, variance_np = mean.cpu().numpy(), variance.cpu().numpy()
        np.savez_compressed(artifact_dir / f"layer_{layer}.npz", mean=mean_np,
                            variance=variance_np, sample_count=sample_count,
                            neuron=np.arange(mean_np.size))
        (artifact_dir / f"layer_{layer}.json").write_text(json.dumps({
            "layer": layer, "samples": sample_count,
            "hidden_width": int(mean_np.size),
            "mean_min": float(mean_np.min()), "mean_max": float(mean_np.max()),
            "variance_min": float(variance_np.min()), "variance_max": float(variance_np.max()),
            "variance_mean": float(variance_np.mean())}, indent=2))
        if plt is not None:
            fig, axes = plt.subplots(2, 1, figsize=(14, 7), constrained_layout=True)
            axes[0].plot(mean_np, linewidth=0.5)
            axes[0].set(title=f"Flow layer {layer}: activation mean", xlabel="hidden neuron", ylabel="mean")
            axes[1].plot(np.sort(variance_np), linewidth=0.8)
            axes[1].set(title=f"Flow layer {layer}: sorted activation variance (VBP score)",
                        xlabel="neuron rank (low → high)", ylabel="unbiased variance")
            path = artifact_dir / f"layer_{layer}_activation_graph.png"
            fig.savefig(path, dpi=160); plt.close(fig); plot_paths.append(str(path))
    summary = {"layers": len(stats), "files": plot_paths,
               "description": "Per-layer MLP activation mean and Welford variance from calibration rollouts."}
    (artifact_dir / "README.json").write_text(json.dumps(summary, indent=2))
    return str(artifact_dir), plot_paths

def vbp_prune_flow_mlp(policy, stats, prune_ratio):
    manifest = []
    for layer_index, (block, (mean, variance, sample_count)) in enumerate(zip(policy.flow_net.layers, stats)):
        fc1, fc2 = block.mlp.fc1, block.mlp.fc2
        width = fc1.out_features
        remove = min(width - 1, int(round(width * prune_ratio)))
        remove_indices = torch.argsort(variance, stable=True)[:remove]
        keep = torch.ones(width, dtype=torch.bool, device=fc1.weight.device)
        keep[remove_indices.to(keep.device)] = False
        # Preserve the pruned neurons' expected contribution: W2_removed E[a_removed].
        with torch.no_grad():
            fc2.bias.add_(fc2.weight[:, remove_indices.to(fc2.weight.device)] @ mean[remove_indices].to(fc2.weight.device))
            new_fc1 = nn.Linear(fc1.in_features, int(keep.sum()), bias=fc1.bias is not None,
                                device=fc1.weight.device, dtype=fc1.weight.dtype)
            new_fc2 = nn.Linear(int(keep.sum()), fc2.out_features, bias=fc2.bias is not None,
                                device=fc2.weight.device, dtype=fc2.weight.dtype)
            new_fc1.weight.copy_(fc1.weight[keep]); new_fc2.weight.copy_(fc2.weight[:, keep])
            if fc1.bias is not None: new_fc1.bias.copy_(fc1.bias[keep])
            if fc2.bias is not None: new_fc2.bias.copy_(fc2.bias)
        block.mlp.fc1, block.mlp.fc2 = new_fc1, new_fc2
        manifest.append({'layer': layer_index, 'original_hidden_neurons': width,
                         'kept_hidden_neurons': int(keep.sum()), 'removed_hidden_neurons': remove,
                         'removed_indices': remove_indices.cpu().tolist(),
                         'variance_min': float(variance.min()), 'variance_max': float(variance.max()),
                         'variance_mean': float(variance.mean()), 'samples': sample_count})
    return manifest

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=['pusht','robomimic_square','robomimic_can'])
    p.add_argument('--checkpoint', required=True); p.add_argument('--output-dir', required=True)
    p.add_argument('--prune-ratio', required=True, type=float, choices=[.10,.25,.50])
    p.add_argument('--episodes', type=int, default=100); p.add_argument('--eval-envs', type=int, default=2)
    p.add_argument('--seed', type=int, default=42); return p.parse_args()

def main():
    a = parse_args(); out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    overrides = ['policy=vita', f'task={a.task}', f'base_dir={ROOT}', f'output_dir={out}',
        f'log_dir={out / "logs"}', f'eval_dir={out / "eval"}', f'checkpoint_path={a.checkpoint}',
        f'seed={a.seed}', f'val.eval_n_episodes={a.episodes}', f'val.eval_n_envs={a.eval_envs}', 'wandb.enable=false']
    with initialize_config_dir(config_dir=str(VITA_CONFIG_DIR), version_base='1.3'):
        cfg = compose(config_name='default_policy', overrides=overrides)
    setup_logging(save_dir=cfg.log_dir, log_file='vbp_pruning_eval.log', debug=False)
    if os.environ.get("VITA_DISABLE_CUDNN", "").lower() in {"1", "true", "yes"}:
        torch.backends.cudnn.enabled = False
        logger.warning("cuDNN disabled by VITA_DISABLE_CUDNN; using CUDA's non-cuDNN convolution kernels")
    _, stats = create_dataset_stats(cfg); policy = get_policy_class(cfg.policy.name)(cfg, stats)
    evaluator = PolicyEvaluator(cfg, policy, device=cfg.device, val_dataloader=None, eval_env=None)
    step = evaluator.load_checkpoint(Path(a.checkpoint))
    if evaluator.ema is not None: evaluator.ema.copy_to(policy.parameters())
    env = create_eval_env(a.eval_envs, cfg.task.env_package, cfg.task.env_name, cfg.task.env_kwargs)
    original_total, original_flow = count_parameters(policy), count_parameters(policy.flow_net)
    activation_stats = collect_stats(policy, env, a.episodes, a.seed, cfg.device)
    activation_dir, activation_plots = save_activation_artifacts(activation_stats, out)
    manifest_layers = vbp_prune_flow_mlp(policy, activation_stats, a.prune_ratio)
    pruning = {'method':'variance-based pruning (VBP)', 'target':'flow_net.layers[*].mlp hidden expansion neurons',
               'score':'unbiased activation variance collected with Welford updates', 'prune_ratio':a.prune_ratio, 'layers':manifest_layers}
    weights = out/'pruned_model.safetensors'; save_file({k:v.detach().cpu().contiguous() for k,v in policy.state_dict().items()}, str(weights))
    (out/'pruning_manifest.json').write_text(json.dumps(pruning, indent=2))
    policy.eval(); policy.reset(); online = eval_policy(env, policy, a.episodes, max_episodes_rendered=0, start_seed=a.seed)['aggregated']
    observation, _ = env.reset(seed=[a.seed+i for i in range(a.eval_envs)]); batch = prepare_batch(policy, observation, cfg.device); batch={k:v[:1] for k,v in batch.items()}
    latency = profile_latency(policy, batch); torch.cuda.reset_peak_memory_stats(); policy.generate_actions(batch); torch.cuda.synchronize()
    result = {'task':cfg.task.name,'checkpoint':a.checkpoint,'checkpoint_step':step,'source_checkpoint_unchanged':True,
      'episodes':a.episodes,'seed_start':a.seed,'calibration_seed_start':a.seed,'pruning':pruning,
      'parameters':{'original_total':original_total,'pruned_total':count_parameters(policy),'original_flow_network':original_flow,'pruned_flow_network':count_parameters(policy.flow_net)},
      'artifact':{'weights':str(weights),'manifest':str(out/'pruning_manifest.json'),
                  'activation_stats':activation_dir,'activation_plots':activation_plots},
      'evaluation':online,'latency':latency}
    (out/'pruning_results.json').write_text(json.dumps(result, indent=2)); env.close()

if __name__ == '__main__': main()
