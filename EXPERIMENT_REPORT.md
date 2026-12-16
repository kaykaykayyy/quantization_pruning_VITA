# Compression of the VITA Flow Network for Robotic Policy Inference

## Abstract

This study evaluates post-training quantization and structured pruning of the flow-network block in VITA, a vision-to-action flow-matching policy. The flow network is a compelling compression target because it contains 12.87 million parameters (approximately 41.6% of the complete 30.9 million-parameter policy) and accounts for 71-72% of measured action-generation latency. Its latency contribution is amplified by the six Euler evaluations used to generate each action chunk. Experiments cover PushT, RoboMimic Square, and RoboMimic Can. We evaluate FP16 casting, dynamic INT8 quantization, L1 structured pruning, and activation variance-based pruning (VBP) at 10%, 25%, and 50% sparsity. Pruned models are evaluated both immediately and after ten epochs of recovery fine-tuning. All behavioral evaluations use 100 episodes beginning at seed 42. The results demonstrate substantial storage and parameter reductions, task-dependent robustness to compression, and strong fine-tuning recovery on the two RoboMimic tasks. They also show that compression-induced behavioral changes cannot be inferred from parameter reduction alone: PushT is materially more sensitive to the current quantization and recovery procedures.

## 1. Background and Motivation

VITA learns a direct transport between observation and action latent spaces rather than generating actions from unstructured Gaussian noise [1]. The checked-in implementation uses a ResNet-18 observer, learned observation projection, residual MLP flow network, and action autoencoder. This structure is well suited to model compression for three reasons.

First, much of the policy is composed of dense linear layers. Dense layers admit direct lower-precision execution and channel-wise structured pruning without introducing irregular sparse kernels. Second, VITA operates in a compact, fixed-width 512-dimensional latent space. The flow MLP can therefore be narrowed internally while preserving the 512-dimensional residual and input/output contracts. The observer, latent interface, ODE solver, and decoder remain unchanged. Third, flow inference repeatedly evaluates the same velocity model. Any cost within one flow evaluation is multiplied by the number of numerical integration steps, which is six in the default configuration.

Compression is relevant beyond model size. Robotic policies often run under strict control-cycle, thermal, memory, and power constraints. Workstation GPUs used for training may not be available on an embedded controller. Reducing the flow block can decrease storage and memory traffic and can potentially reduce action-generation latency while preserving the same observation and action interfaces. This makes flow-network compression a practical route to deploying task policies on smaller computing resources.

The study is also technically significant because most structured-pruning literature focuses on classifiers and transformer vision backbones. A flow policy differs from a classifier: its MLP is evaluated repeatedly inside a numerical solver, its errors perturb a continuous action trajectory, and its final quality is measured through closed-loop task success rather than top-1 classification accuracy. Applying activation-statistics pruning to this setting therefore tests whether redundancy observed in feed-forward vision networks extends to repeated velocity fields used for robotic control. This work should be described as an empirical application of established pruning methods to a flow-based robotic policy, not as proof that no prior robotic flow model has ever been pruned.

## 2. VITA Architecture

The inference path is:

```text
camera images + robot state
  -> ResNet-18 observer and feature concatenation
  -> Linear observation projection
  -> 512-D observation/source latent
  -> six Euler steps through SimpleFlowNet
  -> 512-D action latent
  -> action-decoder MLP
  -> 16-step action trajectory
  -> execute the first eight actions
```

For each camera and observation step, ResNet-18 produces a 512-dimensional pooled visual feature. Camera features and robot state are concatenated and linearly projected to a 512-dimensional observation latent. The default `SimpleFlowNet` maps a current 512-dimensional latent and scalar flow time to a 512-dimensional velocity. A sinusoidal time embedding is transformed by a `256 -> 1024 -> 512` MLP. The latent passes through four time-conditioned residual `FlowNetLayer` blocks followed by LayerNorm and a `512 -> 512` output projection.

Each residual block contains:

- non-affine LayerNorm;
- adaptive time modulation producing gamma, scale, and shift through `512 -> 1536`;
- an MLP expansion `512 -> 2048 -> 512` with GELU;
- a residual connection that keeps the externally visible width at 512.

The two MLP projections contain approximately 2.10M parameters per block, while the time modulator contains approximately 0.79M. Across four blocks, the complete flow network contains 12,865,024 parameters. The internal expansion neurons are the pruning target: removing neuron *j* deletes row *j* of the first projection and column *j* of the second projection. No residual dimension, time-modulation output, policy interface, or action horizon is changed. See the repository architecture analysis [2] and implementation [3].

## 3. Bottleneck Characterization

![Component parameter and latency shares](pruning/report_assets/component_bottleneck.png)

The baseline profiles use FP32, six ODE steps, 200 latency samples, and 100 online evaluation episodes. Component counts and measured generation latency are shown below.

| Task | Total parameters | Flow parameters | Flow parameter share | Flow mean latency | Flow runtime share | End-to-end mean |
|---|---:|---:|---:|---:|---:|---:|
| PushT | 30.878M | 12.865M | 41.66% | 15.10 ms | 71.62% | 21.09 ms |
| Square | 30.953M | 12.865M | 41.56% | 15.28 ms | 71.73% | 21.30 ms |
| Can | 30.953M | 12.865M | 41.56% | 9.50 ms | 71.07% | 13.37 ms |

The visual encoder has 11.17M parameters and, for RoboMimic images, dominates the theoretical FLOP count. Nevertheless, the flow network dominates observed wall-clock latency. This distinction matters: FLOPs alone do not predict latency when kernels differ in shape, launch overhead, utilization, and invocation count. Six sequential flow evaluations produce a latency bottleneck even though the vision backbone has more arithmetic work for high-resolution observations. The ODE sweep supports this explanation: on PushT, end-to-end generation increases from 8.40 ms at one step to 20.93 ms at six steps and 26.03 ms at eight steps.

## 4. Experimental Design

### 4.1 Tasks and checkpoints

The experiments use the best percentage-success checkpoint for PushT, RoboMimic Square, and RoboMimic Can. Baseline success over seeds 42-141 is 69%, 80%, and 94%, respectively. All reported compressed-model evaluations also use 100 episodes beginning at seed 42.

### 4.2 Quantization

Two post-training modes were evaluated:

1. **FP16:** all floating-point parameters and buffers are cast to FP16 and evaluated on CUDA.
2. **Dynamic INT8:** `torch.nn.Linear` layers are dynamically quantized to INT8 using the CPU FBGEMM backend. Convolutions and unsupported operations remain FP32.

These are different deployment backends, so their latency values are not a direct FP16-versus-INT8 hardware comparison. Quantization targets approximately 15.8M linear parameters across the policy, rather than only the flow block. The experiment is nevertheless motivated by and particularly relevant to the flow network because it is dense-linear-heavy and repeatedly invoked.

### 4.3 L1 structured pruning

For every one of the four flow blocks, neuron importance combines normalized incoming and outgoing magnitude:

```text
s_j = ||W1[j,:]||_1 / mean_i ||W1[i,:]||_1
    + ||W2[:,j]||_1 / mean_i ||W2[:,i]||_1
```

The first term includes the absolute first-layer bias. The lowest-scoring 10%, 25%, or 50% of expansion neurons are removed independently in every block. This changes each `512 -> 2048 -> 512` MLP to widths 1843, 1536, or 1024 while leaving the residual width unchanged.

### 4.4 Variance-based pruning

VBP follows Berisha et al. [4]. Forward hooks are registered on the GELU output in every flow-block MLP. A calibration rollout over seeds 42-141 collects per-neuron activation means and variances. Statistics are updated online in float64 using batched Welford aggregation. For an activation batch with count *n_b*, mean *mu_b*, population variance *v_b*, prior count *n*, mean *mu*, and second central moment *M2*:

```text
delta   = mu_b - mu
mu_new  = mu + delta * n_b / (n + n_b)
M2_new  = M2 + n_b*v_b + delta*(mu_b - mu_new)*n*n_b/(n + n_b)
```

The final unbiased variance is `M2/(N-1)`. Neurons with the lowest activation variance are removed independently from each layer. To preserve their expected downstream contribution, the mean activation of removed neurons is folded into the second projection bias:

```text
b2_new = b2 + W2[:, removed] @ E[a_removed]
```

Per-layer means, variances, sample counts, removal indices, and activation graphs are retained with each VBP artifact.

### 4.5 Recovery fine-tuning

Every pruned model is fine-tuned for ten complete dataset epochs using a fresh AdamW optimizer, cosine schedule, gradient clipping, and EMA. PushT uses batch size 64; Square and Can use batch size 32. Final evaluation uses EMA weights. Both raw and EMA weights, optimizer/scheduler state, epoch histories, configuration, and metrics are saved.

### 4.6 Metrics and uncertainty

The primary behavioral metric is percentage success (`pc_success`). RoboMimic maximum reward is binary and therefore matches success rate; PushT also reports average maximum and sum reward. Systems metrics include total and flow-network parameter count, runtime/serialized parameter bytes, mean/median/p95 generation latency, and peak memory.

Each success rate is based on 100 episodes. The report uses 95% Wilson binomial intervals because these behave better than normal intervals near 0% or 100%. However, only aggregate counts were saved. Per-seed binary outcomes are unavailable, so paired McNemar tests cannot be reconstructed. Confidence intervals describe sampling uncertainty but do not by themselves establish that differences between methods are significant.

## 5. Results

### 5.1 Quantization

| Task | FP32 success | FP16 success | INT8 success | FP16 storage reduction | INT8 runtime-byte reduction |
|---|---:|---:|---:|---:|---:|
| PushT | 69% | 55% | 61% | 50.0% | 51.1% |
| Square | 80% | 83% | 77% | 50.0% | 51.2% |
| Can | 94% | 85% | 88% | 50.0% | 51.2% |

FP16 consistently halves parameter storage, while dynamic INT8 reduces reported runtime parameter bytes by approximately 51%. Behavioral retention is task-dependent. Square is robust to FP16 and remains near baseline under INT8. PushT and Can lose 14/8 and 9/6 percentage points under FP16/INT8, respectively. These shifts are not uniformly monotonic with nominal precision, which indicates that backend differences, mixed quantization coverage, and environment stochasticity matter alongside numeric precision.

No controlled quantization speedup claim should be made from the current data. FP16 was evaluated on CUDA, dynamic INT8 on CPU, and baseline profiles are hardware-specific. The current experiment supports a storage-reduction conclusion and a task-performance conclusion, but a latency conclusion requires matched hardware and repeated runs.

### 5.2 Structured parameter reduction

Both pruning criteria produce identical shapes at a given pruning ratio. Across the approximately 30.9M-parameter policy:

| Neurons removed per MLP | Flow parameters | Flow reduction | Whole-policy reduction |
|---:|---:|---:|---:|
| 10% | 12.025M | 6.53% | 2.72% |
| 25% | 10.766M | 16.32% | 6.79% |
| 50% | 8.667M | 32.64% | 13.56% |

The flow reduction is smaller than the neuron-pruning percentage because only the two expansion projections are narrowed; time modulators, input/output projections, and normalization remain unchanged. This distinction should be maintained when reporting “50% pruning”: it means 50% of MLP expansion neurons, not 50% of the entire model.

### 5.3 Immediate pruning and fine-tuning recovery

![Fine-tuned success with Wilson intervals](pruning/report_assets/fine_tuned_success.png)

| Task | Method | 10% immediate / tuned | 25% immediate / tuned | 50% immediate / tuned |
|---|---|---:|---:|---:|
| PushT | L1 | 64 / 57 | 64 / 59 | 63 / 49 |
| PushT | VBP | 57 / 64 | 67 / 54 | 67 / 61 |
| Square | L1 | 74 / 82 | 72 / 87 | 35 / 82 |
| Square | VBP | 73 / 85 | 70 / 90 | 54 / 84 |
| Can | L1 | 96 / 97 | 92 / 96 | 31 / 91 |
| Can | VBP | 92 / 95 | 97 / 95 | 90 / 97 |

Values are percentage success before and after ten-epoch fine-tuning. Full Wilson intervals and parameter/latency values are available in `pruning/report_assets/pruning_results_summary.csv`.

## 6. Discussion

### 6.1 The flow MLP contains exploitable redundancy

The strongest evidence is the recovery of heavily pruned RoboMimic policies. Removing half of every MLP expansion reduces the flow network by 32.6%, yet after fine-tuning Square reaches 82% with L1 and 84% with VBP versus an 80% baseline. Can reaches 91% and 97% versus a 94% baseline. Thus, the original 2048-wide expansions are not strictly necessary for these task/checkpoint combinations. Fine-tuning can redistribute computation among retained neurons while preserving the 512-dimensional transport interface.

### 6.2 VBP is most valuable at aggressive pruning before recovery

At 50% pruning, VBP substantially outperforms L1 before fine-tuning on Square (54% versus 35%) and Can (90% versus 31%). This is consistent with the VBP hypothesis: low-variance activations contribute approximately constant offsets that can be folded into the downstream bias, whereas small weight magnitude does not guarantee low functional contribution. The result is practically meaningful because it improves one-shot retention. After ten epochs, the gap narrows because L1 models recover strongly, although VBP remains higher on Square and Can.

This pattern is not universal. On PushT, both methods remain below baseline after fine-tuning and VBP does not dominate at every ratio. The claim should therefore be “VBP improves aggressive-pruning robustness on the two RoboMimic tasks,” not “VBP always outperforms L1.”

### 6.3 Fine-tuning is a recovery mechanism, not an automatic improvement

Fine-tuning repairs the largest L1 failures: Square 50% rises from 35% to 82%, and Can 50% rises from 31% to 91%. Conversely, every tuned PushT model is worse than its corresponding baseline, and several are worse than their immediately-pruned forms. Plausible explanations include task-specific optimization sensitivity, overfitting over ten epochs, learning-rate/scheduler mismatch, EMA dynamics, and the difference between PushT's dense reward geometry and RoboMimic's binary success objective. The current data do not isolate these causes. A follow-up should evaluate checkpoints at every epoch and tune recovery learning rate separately rather than assume ten epochs is optimal.

### 6.4 Apparent gains over baseline should be interpreted cautiously

Several tuned models exceed baseline by 1-10 percentage points, notably Square VBP-25 at 90%. With 100 episodes, its Wilson 95% interval is approximately 82.6-94.5%, while the 80% baseline interval is approximately 71.1-86.7%; these overlap. Moreover, random image cropping remains active during evaluation in the current observer implementation. Therefore, gains may reflect regularization and recovery training, but the available aggregates do not establish statistical superiority. Multiple independent training seeds and paired per-episode outcomes are required.

### 6.5 Latency results require a controlled rerun

The baseline component profile convincingly establishes the flow-network bottleneck within each run. In contrast, pruning jobs were scheduled across RTX A6000, RTX 4090, and RTX 5880 Ada GPUs. Their 15-25 ms generation measurements cannot be compared as if hardware were fixed. Structured pruning guarantees fewer parameters and matrix operations, but realized latency depends on kernel shapes and device efficiency. A defensible speedup study should pin all variants to one GPU, use the same batch size, warm-up, CUDA synchronization, software stack, and power state, and report repeated-run mean plus confidence intervals.

## 7. Recommended Results and Discussion Structure

For a paper or thesis, organize the section as follows:

1. **Baseline bottleneck analysis:** component parameters, FLOPs, latency shares, and ODE-step scaling.
2. **Quantization:** storage, memory, success retention, and backend-specific latency; avoid cross-device speedup claims.
3. **Pruning efficiency:** distinguish neuron sparsity, flow-network reduction, and whole-policy reduction.
4. **Immediate accuracy retention:** compare L1 and VBP before fine-tuning to isolate ranking quality.
5. **Fine-tuning recovery:** report immediate-to-tuned deltas and final baseline-relative deltas.
6. **Task sensitivity:** contrast PushT with the two RoboMimic tasks.
7. **Deployment trade-offs:** identify Pareto candidates rather than selecting one universal model.
8. **Limitations and statistical validity:** hardware control, repeated training seeds, paired outcomes, stochastic cropping, and calibration/evaluation reuse.

Based on final success and compression, useful candidates are VBP-25 for Square (90%, 6.8% whole-policy reduction), VBP-50 for Can (97%, 13.6% reduction), and VBP-10 for PushT (64%, 2.7% reduction). For PushT, however, the uncompressed 69% baseline remains preferable unless resource constraints justify the performance loss.

## 8. Limitations and Follow-up Experiments

- Calibration and evaluation use the same seed range for VBP. This ensures comparability with L1 but is not a strict held-out calibration protocol. Future work should calibrate on training demonstrations or a disjoint seed set.
- Only one source checkpoint and one fine-tuning run were evaluated per task/configuration. Reported differences mix compression effects with training variance.
- Per-episode outcomes were not saved, preventing paired significance tests.
- Evaluation image cropping is stochastic even in evaluation mode. Deterministic center cropping or episode-level RNG control is needed for fully paired comparisons.
- Latency hardware was not fixed across pruning jobs.
- INT8 uses CPU dynamic quantization while FP16 uses CUDA, so the two modes represent deployment alternatives rather than a controlled precision ablation.
- Quantization covers the full policy (FP16) or all linear layers (INT8), while pruning targets only the flow MLP. A future study should add flow-only quantization and combined quantization-plus-pruning.
- Fine-tuning should be ablated over learning rate, epoch count, frozen versus trainable non-flow modules, and calibration size.

## 9. Reproducibility Artifacts

- Architecture description: `model_architecture.md`
- Baseline profiles: `profile_results.json` (generated by the profiling command in the [README](README.md))
- Quantization results: `*_100ep_results.json` (generated by the quantization commands in the [README](README.md))
- L1 pruning: `pruning/eval_structured_flow_pruning.py`
- VBP hooks, Welford statistics, mean folding, and plots: `pruning/eval_vbp_flow_pruning.py`
- Fine-tuning: `pruning/fine_tune_pruned_flow.py`
- Generated summary CSVs and figures: `pruning/report_assets/`

## References

[1] Gao et al., “VITA: Vision-to-Action Flow Matching Policy,” arXiv:2507.13231, accepted to ICLR 2026. [Official implementation (ucd-dare/VITA)](https://github.com/ucd-dare/VITA) and [paper](https://arxiv.org/abs/2507.13231).

[2] Repository architecture analysis, `model_architecture.md`.

[3] VITA flow implementation, `flare/policies/vita/simple_flow_net.py`; policy integration, `flare/policies/vita/vita_policy.py`.

[4] U. Berisha, J. Mehnert, and A. P. Condurache, “Variance-Based Pruning for Accelerating and Compressing Trained Networks,” ICCV 2025.
