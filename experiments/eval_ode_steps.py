import json
import logging
import os
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from experiments import VITA_CONFIG_DIR
from flare.factory import get_policy_class
from flare.runners.policy_evaluator import PolicyEvaluator
from flare.utils.dataset_utils import create_dataset_stats
from flare.utils.eval import create_eval_env, eval_policy
from flare.utils.logger import setup_logging

logger = logging.getLogger(__name__)


@hydra.main(config_path=str(VITA_CONFIG_DIR), config_name="default_policy", version_base="1.3")
def main(cfg: DictConfig):
    setup_logging(save_dir=cfg.log_dir, log_file="ode_step_eval.log", debug=cfg.debug)
    if os.environ.get("VITA_DISABLE_CUDNN", "").lower() in {"1", "true", "yes"}:
        torch.backends.cudnn.enabled = False
        logger.warning("cuDNN disabled by VITA_DISABLE_CUDNN")

    checkpoint_path = Path(cfg.checkpoint_path)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, stats = create_dataset_stats(cfg)
    policy = get_policy_class(cfg.policy.name)(cfg, stats)
    eval_env = create_eval_env(
        cfg.val.eval_n_envs,
        cfg.task.env_package,
        cfg.task.env_name,
        cfg.task.env_kwargs,
    )
    evaluator = PolicyEvaluator(cfg, policy, device=cfg.device, val_dataloader=None, eval_env=eval_env)
    checkpoint_step = evaluator.load_checkpoint(checkpoint_path)
    if evaluator.ema is not None:
        evaluator.ema.copy_to(policy.parameters())
        logger.info("Using EMA weights for all ODE-step evaluations")

    results = {}
    for num_steps in (1, 2, 4, 8):
        policy.num_sampling_steps = num_steps
        policy.FM.num_sampling_steps = num_steps
        policy.reset()
        logger.info("Evaluating %s ODE step(s) over %s episodes", num_steps, cfg.val.eval_n_episodes)
        metrics = eval_policy(
            eval_env,
            policy,
            cfg.val.eval_n_episodes,
            max_episodes_rendered=0,
            start_seed=cfg.seed,
        )["aggregated"]
        results[str(num_steps)] = metrics
        logger.info("ODE_STEP_RESULT steps=%s metrics=%s", num_steps, metrics)

    payload = {
        "task": cfg.task.name,
        "precision": "float32",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "episodes_per_setting": cfg.val.eval_n_episodes,
        "seed_start": cfg.seed,
        "integration_step_results": results,
    }
    result_path = output_dir / "ode_step_success.json"
    result_path.write_text(json.dumps(payload, indent=2))
    logger.info("ODE_STEP_RESULTS %s", json.dumps(payload))
    logger.info("Saved ODE-step evaluation to %s", result_path)
    eval_env.close()


if __name__ == "__main__":
    main()
