The default VITA flow network is a time-conditioned residual MLP
  operating on one 512-dimensional latent vector per sample. It is not a
  transformer and does not process a token sequence. Its main inference
  path is:

  images + robot state
      ↓
  ResNet-18 observer + concatenation
      ↓
  linear observation projection
      ↓
  512-D observation/source latent
      ↓
  6 Euler flow steps using SimpleFlowNet
      ↓
  512-D predicted action latent
      ↓
  action-decoder MLP
      ↓
  16-step action trajectory
      ↓
  execute/queue first 8 actions

  ## Default Configuration

  The checked-in policy uses:

   Component                                              Default
  ━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   Flow network                                     SimpleFlowNet
  ──────────────────────────  ────────────────────────────────────
   Latent dimension                                           512
  ──────────────────────────  ────────────────────────────────────
   Flow hidden dimension                                      512
  ──────────────────────────  ────────────────────────────────────
   Residual flow layers                                         4
  ──────────────────────────  ────────────────────────────────────
   MLP expansion ratio                                          4
  ──────────────────────────  ────────────────────────────────────
   Expanded MLP width                                       2,048
  ──────────────────────────  ────────────────────────────────────
   Dropout                                                      0
  ──────────────────────────  ────────────────────────────────────
   Flow matcher                Exact OT conditional flow matching
  ──────────────────────────  ────────────────────────────────────
   Inference flow steps                                         6
  ──────────────────────────  ────────────────────────────────────
   Predicted action horizon                                    16
  ──────────────────────────  ────────────────────────────────────
   Executed action horizon                                      8

  See flare/configs/policy/vita.yaml:7.

  ———

  ## 1. Inputs to the Flow Network

  Let:

  - B = batch size
  - S = observation horizon, default 1
  - N = number of cameras
  - D_state = robot-state dimension
  - L = action/observation latent dimension, default 512
  - H = flow hidden dimension, default 512

  The policy first builds an observation representation.

  ### Image branch

  For each camera, the expected input is:

  [B, S, 3, image_height, image_width]

  The observer:

  1. Stacks cameras:

     [B, S, N, 3, image_height, image_width]

  2. Flattens batch, time, and camera:

     [B·S·N, 3, image_height, image_width]

  3. Resizes and randomly crops each image.
  4. Runs an ImageNet-pretrained ResNet-18 through layer4.
  5. Applies global adaptive average pooling:

     [B·S·N, 512, 1, 1]

  6. Flattens back into one feature vector:

     [B, S·N·512]

  The relevant implementation is flare/policies/observers/
  resnet_observer.py:80 and flare/policies/observers/base_observer.py:24.

  ### State branch

  The state starts as:

  [B, S, D_state]

  It is flattened to:

  [B, S·D_state]

  ### Concatenated observer output

  Image and state features are concatenated:

  obs_features:
  [B, S·D_state + S·N·512]

  With the default S=1, this becomes:

  [B, D_state + N·512]

  The policy constructs obs_encoder assuming precisely that latter size:

  obs_dim = number_of_cameras * 512 + state_dim
  obs_encoder = Linear(obs_dim, 512)

  Therefore:

  obs_features [B, N·512 + D_state]
      → Linear
  obs_latents [B, 512]

  There is no activation or normalization after this observation
  projection. See flare/policies/vita/vita_policy.py:43.

  ———

  # 2. Default SimpleFlowNet

  The default flow model is implemented in flare/policies/vita/
  simple_flow_net.py:51.

  Its signature is:

  velocity = flow_net(x, t)

  with:

  x: [B, input_dim] = [B, 512]
  t: [B]
  output velocity: [B, output_dim] = [B, 512]

  The complete operation order is:

  x [B,512]
   ├─ Linear(512 → 512) ──────────────────────────────┐
   │                                                   │
  t [B]                                                │
   └─ sinusoidal embedding 256                         │
      → Linear(256 → 1024)                             │
      → Mish                                           │
      → Linear(1024 → 512)                             │
      → t_embedding [B,512]                            │
                                                       │
  x → FlowNetLayer 1(x, t_embedding)                   │
    → FlowNetLayer 2(x, t_embedding)                   │
    → FlowNetLayer 3(x, t_embedding)                   │
    → FlowNetLayer 4(x, t_embedding)                   │
    → LayerNorm(512)                                   │
    → Linear(512 → 512)                                │
    → velocity [B,512]                                 │

  The same timestep embedding is fed independently to all four residual
  blocks.

  ———

  ## 3. Input Projection

  The current latent state is projected with:

  x = Linear(input_dim, hidden_dim)(x)

  Default shapes:

  [B, 512] → [B, 512]

  No activation or normalization follows this projection.

  This projection permits input_dim and hidden_dim to differ, although both
  are 512 in the default configuration.

  ———

  ## 4. Timestep Embedding MLP

  The scalar timestep enters as:

  t: [B]

  ### Sinusoidal embedding

  SinusoidalPosEmbed(256) creates 128 sine and 128 cosine features:

  [B] → [B, 256]

  The frequencies are geometrically spaced using a base of 10,000. See
  flare/models/pos_embed.py:6.

  ### Timestep MLP sequence

  The embedded timestep then passes through:

  SinusoidalPosEmbed(256)
  → Linear(256, 1024)
  → Mish
  → Linear(1024, 512)

  Shapes:

  t                         [B]
  sinusoidal embedding      [B, 256]
  first linear              [B, 1024]
  Mish                       [B, 1024]
  second linear             [B, 512]

  The resulting [B,512] tensor is a global time-conditioning vector used by
  every flow block.

  ### Activation: Mish

  The timestep MLP uses:

  Mish(z) = z · tanh(softplus(z))

  Mish is smooth and non-monotonic. It appears only in the default
  network’s timestep embedding; the residual MLPs use GELU.

  ———

  # 5. One FlowNetLayer

  Each of the four blocks has two branches:

  1. A timestep-modulation branch.
  2. A normalized residual MLP branch.

  The implementation is flare/policies/vita/simple_flow_net.py:13.

  ## 5.1 Time-modulation branch

  The shared time embedding passes through:

  t_embedding [B,512]
  → SiLU
  → Linear(512, 1536)
  → reshape [B,3,512]
  → split into gamma, scale, shift

  Thus:

  gamma: [B, 512]
  scale: [B, 512]
  shift: [B, 512]

  The three vectors have different functions:

  - scale: multiplicatively modulates normalized features.
  - shift: additively modulates normalized features.
  - gamma: gates the block’s residual MLP output.

  The activation is SiLU:

  SiLU(z) = z · sigmoid(z)

  ## 5.2 Pre-normalization

  The incoming hidden state is:

  x: [B, 512]

  It first passes through:

  LayerNorm(
      normalized_shape=512,
      elementwise_affine=False,
      eps=1e-6
  )

  Shape is unchanged:

  [B,512] → [B,512]

  elementwise_affine=False is important: this LayerNorm has no learned
  scale or bias. Its affine transformation is provided dynamically by the
  timestep instead.

  ## 5.3 Adaptive modulation

  The normalized vector is transformed as:

  x_modulated = LayerNorm(x) * (1 + scale) + shift

  All operations are elementwise:

  [B,512] × [B,512] + [B,512] → [B,512]

  This resembles adaptive LayerNorm conditioning, but the residual update
  also has the separate gamma gate.

  ## 5.4 Expanded MLP

  With hidden_dim=512 and mlp_ratio=4, the MLP is:

  Linear(512 → 2048)
  → approximate GELU
  → Dropout(0)
  → Linear(2048 → 512)
  → Dropout(0)

  The GELU uses PyTorch’s tanh approximation:

  GELU(approximate="tanh")

  Operational shapes:

  [B,512]
  → [B,2048]
  → [B,2048]
  → [B,512]

  Because the default dropout is zero, the dropout layers are identities at
  inference and training unless the configuration is changed.

  ## 5.5 Gated residual update

  The MLP output is gated by gamma and added to the original input:

  x_out = x_in + gamma * MLP(x_modulated)

  Shapes:

  x_in                 [B,512]
  MLP(x_modulated)     [B,512]
  gamma                [B,512]
  x_out                [B,512]

  Consequently, every block depends on:

  - The preceding block’s hidden state.
  - The common timestep embedding.
  - Its own independent modulation projection.
  - Its own independent expanded MLP.

  There are no skip connections between non-adjacent blocks, no attention,
  and no concatenation of observation features at later layers.

  ———

  # 6. Four-Block Dependency Chain

  For blocks k = 1...4, the recurrence is:

  x₀ = input_projection(x_t)

  m_k = Linear_k(SiLU(time_embedding))
  gamma_k, scale_k, shift_k = split(m_k)

  n_k = LayerNorm_k(xₖ₋₁)
  a_k = n_k · (1 + scale_k) + shift_k
  r_k = MLP_k(a_k)

  x_k = xₖ₋₁ + gamma_k · r_k

  The final output is:

  x₄
  → affine LayerNorm(512)
  → Linear(512, 512)
  → predicted velocity v_t

  Unlike the block LayerNorms, the final LayerNorm uses PyTorch defaults
  and therefore has learned affine weight and bias.

  ———

  # 7. Output Semantics

  The default output is not an action trajectory. It is a latent-space
  velocity:

  v_t = flow_net(x_t, t)
  v_t shape = [B, 512]

  The velocity dimension matches the latent state dimension so it can be
  used by the numerical flow update.

  The flow network is therefore learning:

  fθ: R^512 × time → R^512

  Conceptually, it predicts the direction in latent space that moves the
  observation representation toward an action representation.

  ———

  # 8. Default Inference Integration

  The standard sampler starts directly from the observation latent:

  x₀ = obs_latents

  It does not start from Gaussian noise during policy inference because the
  policy passes start=obs_latents.

  For six steps:

  dt = 1 / 6

  for step in 0...5:
      t = step / 6
      velocity = flow_net(x, t)
      x = x + velocity * dt

  The evaluated timesteps are:

  0, 1/6, 2/6, 3/6, 4/6, 5/6

  Every intermediate and final latent has shape:

  [B, 512]

  This is explicit Euler integration:

  xₖ₊₁ = xₖ + (1/6) · fθ(xₖ, k/6)

  After six network evaluations:

  action_latent_pred = x₆: [B,512]

  See flare/flow/flow_matchers.py:41.

  ———

  # 9. Action Decoder

  The predicted action latent is decoded by SimpleActionDecoder, not by the
  flow network itself.

  The default decoder is:

  action latent [B,512]
  → Linear(512 → 512)
  → MLP 1: 512 → 512 → 512
  → MLP 2: 512 → 512 → 512
  → MLP 3: 512 → 512 → 512
  → MLP 4: 512 → 512 → 512
  → Linear(512 → pred_horizon·action_dim)
  → reshape [B, pred_horizon, action_dim]

  Each decoder timm.Mlp uses its default GELU activation. Unlike the flow
  blocks, these decoder MLPs are applied sequentially without explicit
  residual additions.

  For the default prediction horizon:

  actions_pred: [B, 16, action_dim]

  See flare/networks/vita/action_ae.py:226.

  ———

  # 10. Complete Online Inference Path

  select_action() performs the following:

  1. Switches the full model to evaluation mode.
  2. Adds an observation-time dimension:

     image: [B,C,H,W] → [B,1,C,H,W]
     state: [B,D_state] → [B,1,D_state]

  3. Normalizes images and states.
  4. Runs the ResNet observer.
  5. Projects observer features into a [B,512] source latent.
  6. Runs six flow-network/Euler steps.
  7. Decodes the final latent to:

     [B,16,action_dim]

  8. Keeps only the first eight actions:

     [B,8,action_dim]

  9. Unnormalizes them.
  10. Places the eight actions in a queue.
  11. Returns one queued action at each environment call.

  The model recomputes a trajectory only when this queue is empty. Thus,
  after producing a chunk, it executes up to eight actions open-loop before
  incorporating a new observation. See flare/policies/vita/
  vita_policy.py:191.

  ———

  # 11. MeanFlow Alternative

  The repository also contains SimpleMeanFlowNet, selected when:

  flow_net:
    name: simple_mean_flow_net

  It has a materially different conditioning mechanism. See flare/policies/
  vita/simple_mean_flow_net.py:5.

  ## Inputs

  x:        [B, input_dim]
  timestep: [B]
  h:        [B]

  Here h = t-r represents the flow interval length.

  ## Conditioning branches

  timestep [B]
  → unsqueeze [B,1]
  → Linear(1,512)
  → SiLU
  → Linear(512,512)
  → t_emb [B,512]

  The interval branch is identical:

  h [B]
  → [B,1]
  → Linear(1,512)
  → SiLU
  → Linear(512,512)
  → h_emb [B,512]

  They are combined additively:

  time_cond = t_emb + h_emb

  ## Input and residual blocks

  x [B,512]
  → Linear(512,512)
  → hidden state [B,512]

  For each of four layers:

  x_cond = x + time_cond

  residual =
      Linear(512,2048)
      → SiLU
      → Dropout
      → Linear(2048,512)

  x = x + residual

  Unlike SimpleFlowNet:

  - It has no LayerNorm.
  - It has no adaptive scale/shift/gamma modulation.
  - Time conditioning is added before every residual MLP.
  - It uses SiLU rather than GELU in its hidden blocks.
  - It produces two output heads.

  Outputs are:

  u: [B,512]  mean velocity
  v: [B,512]  auxiliary instantaneous velocity
  internal_features: [4,B,512]

  At one-step MeanFlow inference:

  x = observation_latent
  t = 1
  h = 1
  u, _, _ = model(x, t, h)
  x_action = x - u

  The sign is opposite to the standard forward Euler sampler because
  MeanFlow parameterizes its path from the action endpoint toward the
  observation/source endpoint and reverses that displacement during
  generation. See flare/flow/mean_flow_matcher.py:200.

  ———

  # 12. Parameter Counts

  With default dimensions, the approximate trainable parameter counts are:

   Network                  Parameters
  ━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━
   Default SimpleFlowNet    12,865,024
  ───────────────────────  ────────────
   SimpleMeanFlowNet         9,714,176

  For the default network, each residual block contains approximately:

  MLP:
  512→2048 + 2048→512 = 2,099,712 parameters

  time modulator:
  512→1536 = 787,968 parameters

  total per block:
  2,887,680 parameters

  Four blocks account for about 11.55 million of the 12.87 million flow-
  network parameters.

  ———

  # 13. Architectural Findings and Caveats

  ### Initialization ordering issue

  FlowNetLayer._init_weights() initially zeroes the final time-modulator
  projection, presumably so that:

  gamma = scale = shift = 0

  and every block initially behaves as an identity.

  However, after all blocks are created, SimpleFlowNet._init_weights()
  calls:

  self.apply(_basic_init)

  This recursively Xavier-initializes all linear layers, including the
  previously zeroed time-modulator projections. Therefore, the intended
  zero initialization is overwritten.

  As implemented, the blocks do not begin as exact identity
  transformations. If zero-initialized adaptive modulation is intended, the
  modulator layers must be zeroed after the global Xavier initialization.
  Compare flare/policies/vita/simple_flow_net.py:35 with flare/policies/
  vita/simple_flow_net.py:86.

  ### Observation-horizon dependency

  The observer actually returns:

  [B, S·(N·512 + D_state)]

  but obs_encoder is constructed for:

  [B, N·512 + D_state]

  This is valid only when obs_horizon == 1, which is the default. Raising
  the observation horizon without changing obs_dim will cause a linear-
  layer shape mismatch.

  ### Random cropping during evaluation

  Image cropping uses torch.randint() unconditionally. Calling model.eval()
  does not disable it, so inference remains stochastic even with dropout
  disabled. The crop should normally be deterministic—typically center crop
  —when the observer is not training.

  ### Open-loop chunk execution

  The policy predicts 16 actions but queues and executes the first eight.
  New observations do not influence actions 2–8 of that queue. This is
  intentional action chunking, but it is an important latency/control
  dependency.

  ### Configuration compatibility

  SimpleFlowNet accepts (x, t), whereas SimpleMeanFlowNet requires (x,
  timestep, h). Therefore, the selected flow_net.name and flow_matcher.name
  must be compatible:

  standard conditional/exact matcher ↔ SimpleFlowNet
  MeanFlow/improved MeanFlow matcher ↔ SimpleMeanFlowNet

  Mixing these choices will lead to argument or return-type failures.