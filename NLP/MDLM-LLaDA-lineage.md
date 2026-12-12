# MDLM → LLaDA → LLaDA-MoE

Three papers in one line of work on masked diffusion language models (MDMs). Overview of the wider family: [[LLMs#1. The masked / diffusion family]].

| Paper | Main contribution | Scale |
|---|---|---|
| **MDLM** (Sahoo et al., Cornell, NeurIPS 2024, [arXiv:2406.07524](https://arxiv.org/abs/2406.07524)) | the **objective**: masked diffusion is a principled mixture of MLM losses | ~110M |
| **LLaDA** (Nie et al., Renmin + Ant Group, NeurIPS 2025, [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)) | the **paradigm**: diffusion can replace AR for a real LLM | 8B dense |
| **LLaDA-MoE** (Zhu et al., Renmin + Ant Group, Sep 2025, [arXiv:2509.24389](https://arxiv.org/abs/2509.24389)) | the **architecture**: sparse MoE works with the same loss | 7B total, ~1.4B active |

PDFs: `MDLM.pdf`, `LLaDA.pdf`, `LLaDA-MoE.pdf` (vault root).

---

## 1. MDLM: Simple and Effective Masked Diffusion Language Models

**Problem.** Diffusion works very well for images, but on text it trailed autoregressive (AR) models by a wide margin in perplexity. Earlier discrete diffusion (D3PM, SEDD) supported general corruption processes. That meant transition matrices and continuous-time Markov chain theory, which made them complex, numerically fragile and noisy to train.

**Key idea.** Use only one kind of noise, **masking** (also called the "absorbing state"), and simplify the maths as far as it goes.

- **Forward process.** Marginal: $q(z_t \mid x) = \mathrm{Cat}(z_t;\ \alpha_t x + (1-\alpha_t)\,m)$. Each token becomes `[MASK]` with probability $1-\alpha_t$, with $t$ running from 0 (clean) to 1 (fully masked). A masked token stays masked.
- **Reverse process, "SUBS" parameterization.** A network $x_\theta(z_t)$ predicts the clean tokens. Two constraints are built into it:
  - **Zero masking probabilities:** the `[MASK]` logit is set to $-\infty$, so the model never predicts a mask.
  - **Carry-over unmasking:** tokens that are already visible are copied through unchanged.
- **Rao-Blackwellized ELBO.** These constraints make many terms of the D3PM bound exactly 0, which gives a tighter bound with lower variance. In continuous time:

$$
\mathcal{L}^\infty_{\text{NELBO}} = \mathbb{E}_q \int_0^1 \frac{\alpha'_t}{1-\alpha_t} \sum_\ell \log \langle x^\ell_\theta(z^{1:L}_t, t),\ x^\ell \rangle \, dt
$$

  → **a weighted average of BERT-style MLM losses over random mask rates.** The weighting turns BERT-like encoders into proper generative models.
- **Noise-schedule invariance.** Substituting $\gamma = \log(1-\alpha_t)$ shows that the loss does not depend on the shape of $\alpha_t$.
- **Engineering also mattered:** a DiT backbone with rotary embeddings, larger tokenizers (D3PM's 8k vocabulary hurt), a numerically stable loss computed only over masked positions, and low-discrepancy sampling of $t$.
- **Sampling.**
  - Ancestral sampling. If $x_\theta$ is not conditioned on time, a step that unmasks nothing can reuse the cached output, which skips a network call.
  - **Semi-autoregressive (SAR)** generation: the end of the previous block becomes the prefix of the next, which allows text of any length.

**Results.**

| Dataset | AR perplexity | MDLM perplexity bound | Notes |
|---|---|---|---|
| LM1B, 33B tokens | 22.32 | ≤27.04 | SEDD: ≤32.79 |
| LM1B, 327B tokens | 20.86 | ≤23.00 | |
| OpenWebText, 262B tokens | 17.54 | ≤23.21 | SEDD: ≤24.10 |

- Zero-shot, MDLM beats AR on Lambada and on scientific papers (out of domain).
- Fine-tuning BERT with the MDLM loss makes it generative: C4 perplexity bound drops from 78 to 35, with no loss on GLUE.
- The method also works on DNA sequences.

---

## 2. LLaDA: Large Language Diffusion Models

**Question.** Do core LLM abilities (scaling, in-context learning, instruction following) need autoregression? The paper argues they come from the **generative modeling principle**, maximum likelihood ($\max_\theta \mathbb{E}\log p_\theta(x)$), and not from the left-to-right factorization itself.

**Objective.** This is MDLM with the linear schedule $\alpha_t = 1-t$. Then $\frac{\alpha'_t}{1-\alpha_t} = -\frac{1}{t}$, which gives:

$$
\mathcal{L}(\theta) = -\mathbb{E}_{t, x_0, x_t}\left[\frac{1}{t}\sum_{i=1}^{L} \mathbf{1}[x_t^i = M]\,\log p_\theta(x_0^i \mid x_t)\right] \ \geq\ -\mathbb{E}\log p_\theta(x_0)
$$

- **vs BERT:** BERT uses a fixed mask ratio (15%); LLaDA samples $t \sim U[0,1]$.
- **vs MaskGIT:** MaskGIT's loss has no $1/t$ term, so it is not tied to likelihood.

**Recipe.**
- **Pre-training:**
  - 8B transformer with **no causal mask**, LLaMA3-like.
  - Uses vanilla multi-head attention instead of GQA, because there is no KV cache to save anyway.
  - 2.3T tokens, 0.13M H800 GPU-hours, 4096 context.
  - 1% of samples get a random length.
  - Warmup-Stable-Decay learning-rate schedule.
- **SFT:** the same loss on prompt–response pairs; only response tokens are masked and the prompt stays clean. 4.5M pairs. Short responses are padded with `|EOS|`, trained as normal tokens, so the model learns its own response length.
- **Sampling:**
  - Start from a fully masked response and predict every mask at each step.
  - Re-mask a fraction $s/t$ of the predictions, choosing the **lowest-confidence** ones.
  - The number of steps trades quality against speed.
  - Autoregressive and block sampling also work without retraining, but pure diffusion sampling scored best.
- **Likelihood evaluation:** a lower-variance variant that masks exactly $l \sim U\{1..L\}$ tokens.

**Results.**
- Scales comparably to self-trained AR baselines up to $10^{23}$ FLOPs (MMLU, GSM8K, …).
- LLaDA 8B Base beats LLaMA2 7B and is roughly on par with LLaMA3 8B.
- **Reversal curse** (poem line completion):

| Model | Forward | Reversal |
|---|---|---|
| GPT-4o | 82.7 | 34.3 |
| Qwen2.5-7B Instruct | 75.9 | 38.0 |
| LLaDA-8B Instruct | 51.8 | **45.6** |

  The model has no built-in direction, so it does about as well both ways.
- Compatible with classifier-free guidance (CFG); it is not used in the main results, to keep the comparison with AR fair.

---

## 3. LLaDA-MoE: A Sparse MoE Diffusion Language Model

**Question.** MoE is standard in AR LLMs. Does it work for MDMs pre-trained from scratch? The authors report no earlier work had done this.

**What's unchanged.** The pre-training loss (their Eq. 2) and SFT loss (their Eq. 5) are LLaDA's. Sampling is still mask-predict with low-confidence remasking, run semi-autoregressively by default.

**What's new.**
- **Architecture:**
  - 16 layers, hidden dimension 2048, 16 attention heads.
  - **64 experts, 8 active per token** (the Figure 2 caption says top-2).
  - 7B non-embedding parameters, **1.4B active**.
  - RMSNorm, SwiGLU, RoPE, QK-layernorm.
- **Routing:** $o_t = \sum_{i \in \text{Top}k} p_{t,i} E_i(h_t)$, with a load-balancing loss (weight 0.01) and a router z-loss (weight 0.001).
- **Training (about 20T tokens):**

  | Stage | Tokens | Notes |
  |---|---|---|
  | Pretrain 1 | 10T | mixed corpus |
  | Pretrain 2 | 10T | reweighted toward math and code |
  | Anneal 1 | 500B | high-quality text |
  | Anneal 2 | 500B | context 4k → 8k, RoPE base 10k → 50k |
  | SFT | — | samples capped at 4k (padding to 8k with EOS hurt) |

- **Variable-length training:** in 1% of steps, the input is cut to $\ell \in [8, 4096]$ tokens. This narrows the mismatch between always-4k training and shorter inference contexts.
- **Multi-turn SFT:** sample a target turn, keep the earlier turns as prompt, and mask only the target response.

**Results.**

| Model | Active params | Instruct avg score |
|---|---|---|
| **LLaDA-MoE-7B-A1B-Instruct** | ~1B | **53.12** |
| LLaDA-8B-Instruct | 8B | 42.65 |
| LLaDA-1.5 (+DPO) | 8B | 45.56 |
| Dream-v0-7B | 7B | 46.51 |
| Qwen2.5-3B-Instruct (AR) | 3B | 53.51 |

The largest gains are on math and code: MATH 58.7 vs 42.2, and MBPP 70.0 vs 41.0.

---

## How they connect

```
D3PM / SEDD  (general discrete diffusion, complex)
     │  restrict to masking, Rao-Blackwellize the loss
     ▼
MDLM       objective + recipe, ~110M, perplexity close to AR
     │  same loss (α_t = 1−t → 1/t weight), scale to 8B, add SFT
     ▼
LLaDA      a real LLM: in-context learning, instruction following, reversal
     │  same loss and sampler, dense FFN → sparse MoE, 2.3T → ~20T tokens
     ▼
LLaDA-MoE  ~1B active params beat the 8B dense diffusion LMs
```

- **Shared core:**
  - Forward process: mask each token with probability $t$.
  - Loss: masked cross-entropy weighted by $1/t$, an upper bound on negative log-likelihood.
  - Model: a bidirectional transformer that predicts the masked tokens.
  - Inference: iterative unmasking.
- **Semi-autoregressive / block sampling** throughout:
  - MDLM introduces it.
  - LLaDA treats it as optional.
  - LLaDA-MoE uses it by default.
- **Persistent cost:** bidirectional attention means **no KV cache**, so every denoising step runs over the whole sequence. This is one reason fewer active parameters, via MoE, matters for inference cost.
