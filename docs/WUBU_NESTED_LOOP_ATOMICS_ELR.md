# WuBu Nested Loop Atomics — Elastic Latent Recurrence (`arXiv:2610.12582`)

> **Paper:** Faisal Ladhak, Shantanu Acharya, Santiago Akle Serano, Simeng Sun, Boris Ginsburg, Krishna C Puvvada (NVIDIA, Oct 8, 2026) — *"One Model to Loop Them All: Elastic Latent Recurrence for Language Models"* ([`arXiv:2610.12582`](https://arxiv.org/abs/2610.12582)).
> **Mother Seed:** `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (Koi-4B / Dory2.0 hybrid Householder Gated DeltaProduct + sparse GQA + 4-loop ELR).
> **WuBu Principle:** *Loop WuBus inside WuBus — every WuBu Atomic is a self-contained Poincaré ball block that can nest recursively inside parent balls and spin elastically $k \in \{1,\dots,K\}$ times with zero one-loop tax.*

## 1. Exact ELR Equations → WuBu Poincaré Ball Nesting

### 1.1 Three-Block Atomic Split & Nested Ball Hierarchy
- **Paper (Section 3.1):** Split unique layers into Input block $\mathcal{I}$ (~25%), Recurrent block $\mathcal{R}_\theta$ (~50%), Output block $\mathcal{O}$ (~25%). At $k=1$, $D_{\mathrm{eff}}(1) = D_{\mathrm{unique}}$ (zero one-loop compute tax).
- **WuBu Nesting:** Each WuBu Atomic is a modular Poincaré ball shell $B_c^d$ (`wubu_model.h` / `wubu_elastic_loop.h`). Parent balls $\mathcal{I}$ lift tokens/pixels/audio into nested tangent spaces, inner recurrent balls $\mathcal{R}_\theta$ spin $k$ times *inside* the parent ball's curvature $c_\ell$, and outer balls $\mathcal{O}$ project back to logits/canvas/audio. **Recursive WuBu-in-WuBu:** any recurrent ball $\mathcal{R}_\theta$ can itself contain nested child recurrent balls with their own learned curvature $c_{\text{child}}$ and elastic loop budget $K_{\text{child}}$.

### 1.2 Adaptive-Delta Geodesic State Update (Eq. 2)
- **Paper:**
  $$\tilde{s}_i = s_{i-1} + h^{\mathrm{in}}, \qquad r_i = \mathcal{R}_\theta(\tilde{s}_i)$$
  $$\beta_i = \sigma(W_\beta \tilde{s}_i + b_\beta) \odot \operatorname{softplus}(\gamma)$$
  $$s_i = s_{i-1} + \beta_i \odot (r_i - s_{i-1})$$
  Initialized with $W_\beta = 0, b_\beta = 0, \gamma = 0 \implies \beta_i \approx 0.35$. Adds only $d^2 + 2d$ parameters shared across all loops.
- **WuBu Manifold Translation:** On Poincaré ball $B_c^d$, replace Euclidean subtraction/addition with Möbius geodesic interpolation at the tangent space of $s_{i-1}$:
  $$\tilde{s}_i = s_{i-1} \oplus_c h^{\mathrm{in}}, \qquad v_i = \log_{s_{i-1}}^c(r_i), \qquad s_i = \exp_{s_{i-1}}^c(\beta_i \odot v_i)$$
  Guarantees strict interior ball closure ($\|s_i\|_2^2 < 1/c$) at arbitrary loop depth $k$.

### 1.3 Mixed-Depth Training with One-Loop Rank Overrides (Eq. 3)
- **Paper:** Sample $k \sim \mathrm{Uniform}\{1,\dots,K\}$ per microbatch, and force a rotating fraction $f$ of microbatches/ranks in every optimizer update to execute $k=1$:
  $$p_1 = \frac{1}{K} + \left(1 - \frac{1}{K}\right) f \approx \frac{1}{3}, \qquad \bar{k} = f + (1 - f)\frac{K+1}{2}$$
- **WuBu CPU Implementation:** In `wubu_fast` gradient accumulation (`--accum-steps`), force $\approx 1/3$ of microbatches inside every single optimizer step to run $k=1$ and the remaining microbatches to run sampled $k \in \{2,\dots,K\}$, averaging both 1-loop and $k$-loop gradients before the Riemannian AdamW / Riemann-Muon step.

### 1.4 Dual `(loop_index, loop_budget)` Zero-Init Conditioning (Eq. 4)
- **Paper:** Condition pass $i$ of $k$ on progress $\tau_i = i/k$ and budget $\kappa = k/K$:
  $$c_i = \mathrm{MLP}([\phi(\tau_i);\;\phi(\kappa)])$$
  Modulate each recurrent and output layer with AdaLN/FiLM + low-rank adapter + residual gate:
  $$\tilde{x} = (1 + \lambda(c_i)) \odot \mathrm{RMSNorm}(x) + \mu(c_i)$$
  $$\hat{x} = \tilde{x} + A(g(c_i) \odot B \tilde{x})$$
  $$y = x + (1 + \omega(c_i)) \odot f(\hat{x})$$
  Entry re-injection for $i \ge 2$ (`z_1 = \tilde{s}_1`, `z_{i \ge 2}` modulated + $\eta(c_i) \odot h^{\mathrm{in}}$) and exit gate:
  $$s_i = s_{i-1} + (\pi_i + g_{\mathrm{exit}}(c_i)) \odot \beta_i \odot (r_i - s_{i-1}), \qquad \pi_1 = 1,\; \pi_{i>1} = 0$$
- **Exact Zero-Init Preservation:** Initializing all conditioning heads ($\lambda, \mu, \omega, g, g_{\mathrm{exit}}, \lambda_e, \mu_e, \eta$) to zero preserves the 1-loop checkpoint's exact function at every $k$ on step 0 of the elastic switch — matching WuBu's GradMax function-preserving atomic growth (`src/wubu_physics_scale.c`)!

### 1.5 Three Cost-Reduction Pillars (Section 3.4)
1. **Delayed Mixed-Depth Training (Eq. 5):** Pretrain fast at $k=1$ for fraction $(1-\rho)$ of tokens, then switch on mixed-depth ELR with zero-init conditioning for the final $\rho$ fraction — achieves *lower* loss than mixed-depth from scratch at $(1-\rho) + \rho \cdot D_{\mathrm{eff}}(\bar{k})/D_{\mathrm{eff}}(1)$ compute. Ideal for 4-CPU `wubu_fast` training!
2. **Cross-Loop Route Replay (MoE):** Compute `wubu_ball_moe.c` expert routing once on loop $i=1$ and reuse those routes/weights on loops $2 \dots k$, scaling the loop-1 load-balancing aux loss by $k$. Cuts mixed-depth update time by **11.7%** with zero accuracy loss.
3. **Last-Loop KV Caching:** Overwrite a single KV cache slot per recurrent attention layer across loops so loop-$i$ queries attend to prior tokens' final-loop KV and current token's loop-$i$ KV. Holds attention KV memory constant at **1-loop size** regardless of $k$!

## 2. Empirical Targets from `arXiv:2610.12582`
| Model | 1-Loop vs Non-Recurrent Baseline | 4-Loop Gain | Notes |
|---|---|---|---|
| 4B Dense Hybrid | `-0.52` pts (10-task avg) | `+7.25` pts | Zero 1-loop latency tax |
| 30B-A3B MoE Hybrid | `+1.04` pts (beats baseline!) | `+4.75` pts | Cross-loop route replay `-11.7%` update time |
| Koi-4B / Dory2.0 | AA Index `18` (matches Qwen3.5-4B) | AA Index `29` (`+11` pts) | Single checkpoint, last-loop KV cache |

## 3. WuBu Integration Checklist
- [x] Cataloged in Legion of Papers (`research/Q4_2026_TOP250_WUBU_CATALOG.md` #98 + `research/LEGION_OF_PAPERS.md` + this blueprint).
- [ ] `code12` (`wubu_elastic_loop.h/.c` + `wubu_wizard_shard.h/.c`): Pure C11 CPU Dory2.0-4B safetensors HTTP-Range ripper + ELR adaptive-delta, dual `(tau_i, kappa)` zero-init conditioning, and last-loop KV cache.
- [ ] Wire `wubu_ball_moe.c` Cross-Loop Route Replay (`-11.7%` update cost) + `--elr-one-loop-frac 0.33` mixed-depth microbatch override into `wubu_fast` + recursive nested WuBu-in-WuBu ball loops.
