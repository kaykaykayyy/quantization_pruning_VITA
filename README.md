# VITA Flow Compression — Reproducibility Package

These are independent compression experiments for [VITA: Vision-to-Action Flow Matching Policy](https://arxiv.org/abs/2507.13231) by Gao et al. The [official implementation is `ucd-dare/VITA`](https://github.com/ucd-dare/VITA). This repository does not include upstream VITA or its bundled packages; the experiments use a separate checkout of upstream commit [`f9ce88e`](https://github.com/ucd-dare/VITA/commit/f9ce88edaafe33aa673ad8ad0e6431ea26dd3b81).

The experiments cover PushT and RoboMimic Square/Can. See the [experiment report](EXPERIMENT_REPORT.md), the [architecture notes](model_architecture.md), and the [reference tables and figures](pruning/report_assets/). This package includes experiment scripts and summary results, but not datasets, original checkpoints, or raw run logs. The workflow can be rerun by training new checkpoints. Exact reproduction of the reported scores requires the original checkpoints and dataset snapshots; latency also depends on hardware and software.

## 1. Install

From the repository root on Linux, use Python 3.10.18, Git, FFmpeg, and an NVIDIA GPU with a driver compatible with the installed PyTorch CUDA build. GPU training, profiling, FP16 evaluation, and pruning use CUDA; dynamic INT8 evaluation runs on CPU. Use an EGL-capable headless rendering setup for RoboMimic on a server. Conda or Mamba can create the environment:

```bash
conda create -y -n vita-repro -c conda-forge python=3.10.18 pip cmake ffmpeg
conda activate vita-repro
export VITA_ROOT="$(realpath -m ../VITA-upstream)"
git clone https://github.com/ucd-dare/VITA.git "$VITA_ROOT"
git -C "$VITA_ROOT" checkout --detach f9ce88edaafe33aa673ad8ad0e6431ea26dd3b81
python prepare_upstream.py "$VITA_ROOT"

python -m pip install -c constraints.txt -r "$VITA_ROOT/requirements.txt" \
  -e "$VITA_ROOT/lerobot" -e "$VITA_ROOT/gym-av-aloha" -e "$VITA_ROOT" \
  matplotlib safetensors
# Only needed for RoboMimic Square / Can:
python -m pip install -c constraints.txt -e "$VITA_ROOT/gym-robomimic"
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

`prepare_upstream.py` modifies only the separate, pinned checkout. It selects the flow network used in the experiments, fixes FP16 dtypes and dataset subset indexing, and enables an opt-out of cuDNN. It refuses to overwrite conflicting local edits. The dependency pins are not a full lockfile. The LeRobot and AV-ALOHA packages from upstream are used even for PushT. No Weights & Biases account is required. Setup and preprocessing require internet access unless dependencies and datasets are cached.

## 2. Prepare data

Run from the repository root and keep these environment variables set in each shell. For one task, run only its corresponding conversion command.

```bash
export FLARE_DATASETS_DIR="$PWD/dataset/zarr"
export HF_LEROBOT_HOME="$PWD/dataset/lerobot_cache"
export MUJOCO_GL=egl  # Headless RoboMimic; not needed for PushT
export VITA_DISABLE_CUDNN=1  # Match the reference experiment jobs
mkdir -p "$FLARE_DATASETS_DIR" "$HF_LEROBOT_HOME"

python "$VITA_ROOT/gym-av-aloha/scripts/convert.py" --repo lerobot/pusht
python "$VITA_ROOT/gym-av-aloha/scripts/convert.py" --repo iantc104/robomimic_sim_square
python "$VITA_ROOT/gym-av-aloha/scripts/convert.py" --repo iantc104/robomimic_sim_can
```

The converter expects the LeRobot v2.1 dataset format and writes each processed dataset to `$FLARE_DATASETS_DIR/<repo-id>` with a `config.json`. If the Hub no longer serves a compatible revision, place a compatible local snapshot at `$HF_LEROBOT_HOME/<repo-id>` before conversion. Keep track of which dataset revision you used when comparing runs.

## 3. Train a baseline

Use `task=pusht`, `task=robomimic_square`, or `task=robomimic_can`. Use batch size `64` for PushT and `32` for Square or Can. The default schedule runs 100,000 steps.

```bash
TASK=pusht
BATCH=64
RUN="$PWD/runs/$TASK"
python -m flare.train policy=vita "task=$TASK" "output_dir=$RUN/train" \
  seed=42 "train.batch_size=$BATCH" train.num_workers=4 \
  val.batch_size=64 val.eval_n_envs=2 wandb.enable=false

CKPT="$RUN/train/checkpoints/best_pc_success"
test -f "$CKPT/model.safetensors" && test -f "$CKPT/training_state.pt"
```

`CKPT` must point to a checkpoint **directory**, not a weights file. To use a compatible checkpoint you already have, point `CKPT` at that directory instead. Use only trusted checkpoints: evaluation deserializes `training_state.pt` with `weights_only=False`.

## 4. Evaluate and profile

Keep `TASK`, `RUN`, and `CKPT` from the previous step. The reported experiments use 100 rollout episodes, beginning at seed 42. Reduce `val.eval_n_episodes` to `2` for a shorter smoke run.

```bash
EVAL_ARGS=(policy=vita "task=$TASK" "checkpoint_path=$CKPT" seed=42
  val.eval_n_episodes=100 val.eval_n_envs=2 val.batch_size=64
  train.num_workers=4 wandb.enable=false)

python -m flare.eval "${EVAL_ARGS[@]}" "output_dir=$RUN/eval"
python -m experiments.profile_inference "${EVAL_ARGS[@]}" "output_dir=$RUN/profile"
python -m experiments.eval_ode_steps "${EVAL_ARGS[@]}" "output_dir=$RUN/ode_steps"

for MODE in fp16 int8; do
  VITA_QUANT_MODE="$MODE" python -m experiments.eval_quantized "${EVAL_ARGS[@]}" \
    "output_dir=$RUN/quantization/$MODE"
done
```

Look for `profile_results.json`, `ode_step_success.json`, and `{fp16,int8}_100ep_results.json` in their respective output directories. FP16 uses CUDA and INT8 uses CPU, so their latencies do not isolate the effect of precision.

## 5. Prune and fine-tune

Run L1 magnitude pruning or variance-based pruning (VBP) with ratio `0.10`, `0.25`, or `0.50`. Use a separate output directory for each method and ratio. VBP collects activation statistics from simulator rollouts; calibration and evaluation reuse the same seed range in this implementation.

```bash
RATIO=0.25
for METHOD in structured vbp; do
  PRUNED="$RUN/pruning/$METHOD/$RATIO"
  python "pruning/eval_${METHOD}_flow_pruning.py" --task "$TASK" \
    --checkpoint "$CKPT" --output-dir "$PRUNED" --prune-ratio "$RATIO" \
    --episodes 100 --eval-envs 2 --seed 42
  python pruning/fine_tune_pruned_flow.py --task "$TASK" \
    --pruning-dir "$PRUNED" --epochs 10 --batch-size "$BATCH" \
    --episodes 100 --eval-envs 2 --seed 42
done
```

The pruning scripts save `pruned_model.safetensors`, `pruning_manifest.json`, and `pruning_results.json`. Fine-tuning adds `fine_tuned_results.json` and saves its weights, state, and config separately. Use the report's summary CSVs to compare success rates, parameter counts, and latency with the reference runs.

## Citation and licensing

Please cite Gao et al. and credit the [official VITA GitHub repository (`ucd-dare/VITA`)](https://github.com/ucd-dare/VITA) when using this package. This package's pruning experiments are separate from the upstream paper. The VBP experiments are based on the method of [Berisha, Mehnert, and Condurache](https://github.com/boschresearch/variance-based-pruning).

```bibtex
@article{gao2025vita,
  title={VITA: Vision-to-Action Flow Matching Policy},
  author={Gao, Dechen and Zhao, Boqi and Lee, Andrew and Chuang, Ian and
          Zhou, Hanchu and Wang, Hang and Zhao, Zhe and Zhang, Junshan and Soltani, Iman},
  journal={arXiv preprint arXiv:2507.13231},
  year={2025},
  url={https://arxiv.org/abs/2507.13231}
}
```

Upstream VITA is governed by its [own license](https://github.com/ucd-dare/VITA/blob/f9ce88edaafe33aa673ad8ad0e6431ea26dd3b81/LICENSE). Review its terms before using or modifying the upstream code. This repository does not redistribute upstream VITA, LeRobot, or the simulator packages.
