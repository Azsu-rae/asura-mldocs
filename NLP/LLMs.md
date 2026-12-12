
Several of these are recent (2024–2025), so I checked the original papers. One correction up front: I can't find any model called "ILADA". The model with the features you listed (mixture of experts, a likelihood bound, parallel masked decoding) is **LLaDA**, spelled with two L's and pronounced roughly "lah-dah". "LADA/ILADA" is probably that name heard aloud. I've treated it that way below.

## 1. The masked / diffusion family

> Deep dive on MDLM → LLaDA → LLaDA-MoE: [[MDLM-LLaDA-lineage]]

### MLM: Masked Language Modeling

**What it is.** Randomly hide some tokens (BERT hides 15%, replacing them with `[MASK]`), then train the model to predict them using context on _both_ sides. This lets the model be bidirectional at every layer, which a left-to-right LM can't be.

**First appeared.** The idea is old: it's the _Cloze task_, a reading-comprehension test from psycholinguistics (Taylor, 1953). The neural pretraining objective and the name "masked LM" come from **BERT (Devlin et al., Oct 2018)**.

**Limitation.** MLM is a training objective for _representations_, not a way to generate text. BERT only ever learns to fill in about 15% of tokens, and it has no principled way to write a sentence from nothing. The rest of this family is largely about fixing that.

### MDLM: Masked Diffusion Language Model

**First appeared.** Sahoo et al., "Simple and Effective Masked Diffusion Language Models", arXiv June 2024, published at NeurIPS 2024 (Cornell / Kuleshov group).

**What it is.** It treats masking as a _diffusion process_ over discrete tokens:

- **Forward process:** start from clean text and mask more and more tokens as a "time" t goes from 0 to 1. At t = 1 everything is `[MASK]`.
- **Reverse process:** a Transformer learns to unmask, i.e. to predict the original tokens from a partially masked sequence.

**Key result.** MDLM simplified the training loss and showed that it has a simple form: it is a weighted average of masked language modeling (MLM) losses (Devlin et al., 2018), and can be used to endow BERT-style, encoder-only models with principled generation capabilities. In plain terms, a diffusion LM is a BERT trained with _every_ masking ratio from 0% to 100% instead of a fixed 15%, with a weighting that makes the loss a proper likelihood bound. That is what turns a fill-in-the-blanks model into a generative one.

**Lineage.** Discrete diffusion with an absorbing `[MASK]` state comes from D3PM (Austin et al., 2021). SEDD (Lou et al., 2023) narrowed the gap with autoregressive models. MDLM showed that a simple, well-engineered masked version works best among diffusion models. It achieves a new state-of-the-art among diffusion models, and approaches AR perplexity, but that was still at GPT-2 scale.

### LLaDA: Large Language Diffusion with mAsking

**First appeared.** Nie et al. (Renmin University + Ant Group), arXiv:2502.09992, submitted 14 Feb 2025.

**What it is.** MDLM-style masked diffusion, scaled to LLM size and trained like a modern LLM (pretraining + SFT). LLaDA employs a forward data masking process and a reverse generation process, parameterized by a Transformer to predict masked tokens. The Transformer has **no causal mask**: every position attends to every other position.

The items you listed:

- **The likelihood bound.** One correction here: it's a bound on the _negative_ log-likelihood, not on the likelihood. The training loss upper-bounds the NLL, which means it gives a _lower_ bound on the log-likelihood, like an ELBO. The paper says it provides a principled generative approach for probabilistic inference by optimizing a likelihood lower bound. Minimizing the loss pushes the true likelihood up, which is why this counts as a real generative model and not just a heuristic. The masking ratio t is sampled uniformly for each sequence, and each masked token's loss is weighted by 1/t.
- **Iterative parallel masking (the sampling procedure).** To generate, start with the prompt followed by an all-`[MASK]` answer of fixed length. At each step, predict _all_ masked positions at once, keep the most confident predictions, and **remask** the rest. Repeat for N steps. Several tokens are committed per step, in any order rather than left to right. The idea of iterative parallel decoding is older: Mask-Predict (Ghazvininejad et al., 2019) for translation and MaskGIT (Chang et al., 2022) for images. LLaDA applies it to an LLM.
- **Results.** LLaDA 8B is competitive with strong LLMs like LLaMA3 8B in in-context learning and, after SFT, exhibits impressive instruction-following abilities in case studies such as multi-turn dialogue. One notable finding is that because LLaDA has no built-in direction, it addresses the reversal curse, surpassing GPT-4o in a reversal poem completion task.
- **Why it matters.** The paper argues that LLM capabilities come from generative modeling principles in general (maximum likelihood), not from autoregression specifically.

### LLaDA-MoE: the "experts" version

**First appeared.** arXiv:2509.24389, submitted 29 Sep 2025.

**What it is.** LLaDA with a sparse Mixture-of-Experts Transformer: a large language diffusion model with the Mixture-of-Experts (MoE) architecture, trained from scratch on approximately 20T tokens. In an MoE layer, a router sends each token to a few expert feed-forward networks, so only a fraction of the weights are active for any token. Here, each MoE layer consists of 64 experts, but only the top-8 experts are activated per token, resulting in a model with 7 billion total parameters but only 1.4 billion active parameters during inference. The MoE idea itself comes from Shazeer et al. (2017), "Outrageously Large Neural Networks". There's also LLaDA 1.5 in between (focused on preference alignment), and a follow-up LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models from 2026.

## 2. Autoregressive / causal language models (CLM)

**What it is.** Factor the probability of a sequence with the chain rule, p(x₁…xₙ) = ∏ p(xᵢ | x₁…xᵢ₋₁), and train the model to predict each token from the ones before it. Generation produces one token at a time, left to right, and each output is fed back in as input. This is GPT's objective and the one used by almost every chat LLM.

**Why "causal".** In a Transformer, the left-to-right constraint is enforced by a **causal attention mask**: a triangular mask that stops position i from attending to positions after i. The name comes from that mask. "Information only flows from past to future."

**First appeared.** The term has several layers of origin:

- **"Autoregressive"** comes from statistics and time-series analysis: autoregressive (AR) models of the 1920s (Yule, Walker), meaning "regressing a variable on its own past values".
- **Predicting the next symbol** as a model of language goes back to Shannon (1948/1951).
- **Neural autoregressive LMs:** Bengio et al. (2003), then RNN LMs (Mikolov, 2010).
- **The Transformer causal mask:** the decoder in Vaswani et al. (2017). It became the standalone pretraining recipe with **GPT (2018)**.
- **The acronym "CLM"**, set against MLM, was popularized by XLM (Lample & Conneau, 2019), which compared CLM, MLM and TLM (translation LM) objectives. Hugging Face later adopted the CLM/MLM naming.

**AR vs. masked diffusion in short.** AR gives an exact likelihood, cheap training (every token is a target in one pass) and KV caching. But generation is strictly sequential and one-directional. Masked diffusion gives bidirectional context and parallel, any-order decoding. The cost is that it only optimizes a likelihood bound, and fast inference is harder: no standard KV cache, and quality drops if you commit too many tokens per step.

## 3. VLA: Vision-Language-Action model

**What it is.** A model that takes **camera images + a natural-language instruction** and outputs **robot actions** directly, such as end-effector movements and gripper commands. The main trick: build it from a pretrained vision-language model (VLM) and **treat actions as just another kind of token**. Continuous actions are discretized into bins and written as token strings, so the same Transformer that answers visual questions can also "speak robot".

**First appeared.** The name comes from Google DeepMind's **RT-2** (arXiv, 28 Jul 2023). The paper's authors represent actions as text tokens and incorporate them directly into the training set of the model in the same way as natural language tokens. We refer to such category of models as vision-language-action models (VLA). They co-fine-tuned PaLI-X and PaLM-E on web vision-language data and robot trajectories together, and the transfer from web knowledge was substantial: improved performance on previously unseen scenarios by the robot, from RT-1's 32% to 62%.

**Lineage.**

- _Before:_ Gato (DeepMind, 2022), one tokenized Transformer for games, chat and robot control. RT-1 (late 2022), a robotics Transformer trained only on robot data. PaLM-E (March 2023), a VLM grounded in robot sensor data, but used for planning rather than outputting low-level actions.
- _After:_ OpenVLA (2024), an open-source 7B VLA. π0 from Physical Intelligence (late 2024), which replaces discrete action tokens with a _flow-matching_ action head to get smooth continuous control.

That last point connects back to section 1: action generation is moving away from autoregressive, one token at a time, toward diffusion/flow-style parallel generation, the same shift LLaDA is making for text.

Here's the history of pretrained language representations, from the early neural LMs up to the period right after GPT and BERT. Dates are mostly the first public arXiv release, which is often months before the conference version.

## Prelude: neural language models and static embeddings (2003–2014)

- **2003: Bengio et al., _A Neural Probabilistic Language Model_.** The first serious neural LM. It learns a word-embedding table as a by-product of predicting the next word, so the "embeddings as a side effect of language modeling" idea starts here.
- **2008/2011: Collobert & Weston, _NLP (almost) from Scratch_.** Pretrains word embeddings on unlabeled text and reuses them across tagging tasks (POS, chunking, NER, SRL). This is an early statement of the transfer-learning thesis.
- **2010: Mikolov's RNNLM.** Recurrent LMs beat n-gram models, and RNNs became the standard backbone for language modeling.
- **Jan 2013: word2vec (Mikolov et al.).** Skip-gram and CBOW. Cheap, scalable, and it produced the famous analogy arithmetic (king − man + woman ≈ queen). Pretrained embeddings became a standard first layer in NLP models.
- **Oct 2014: GloVe (Pennington et al.).** Embeddings from global co-occurrence statistics. It and word2vec were the default embeddings until 2018.
- **Sept 2014: Seq2seq (Sutskever et al.) and attention (Bahdanau et al.).** These don't belong to the pretraining story directly, but they set up the encoder–decoder and attention machinery the rest of the timeline builds on.

**The limitation of this whole era:** each word gets one vector regardless of context, and only the first layer of a model is pretrained. Everything above it starts from scratch for every task.

## Precursors: pretraining more than the embedding layer (2015–2017)

- **Aug 2015: Byte-pair encoding for NMT (Sennrich et al.).** Subword tokenization. GPT later adopts BPE, and it becomes universal.
- **Nov 2015: Dai & Le, _Semi-supervised Sequence Learning_.** Pretrain an LSTM as a language model (or autoencoder), then fine-tune the whole network on classification. This is conceptually the GPT recipe, three years early, but at a small scale and with modest results, so it got little attention.
- **Feb 2016: Jozefowicz et al., _Exploring the Limits of Language Modeling_.** A large char-CNN + LSTM LM on the 1B Word Benchmark. This is the direct architectural ancestor of ELMo's biLM.
- **Jul 2016: fastText (Bojanowski et al.).** Subword-aware static embeddings, which handle rare words and morphology.
- **Apr 2017: TagLM (Peters et al.).** Concatenates pretrained biLM states into a sequence tagger and gets big NER/chunking gains. This is ELMo's first version.
- **Apr 2017: Radford et al., the "sentiment neuron".** A byte-level LSTM trained only to predict Amazon reviews ends up with a single unit that tracks sentiment. It's OpenAI's evidence that unsupervised LMs learn useful features, and it led directly to GPT.
- **Jun 2017: The Transformer (Vaswani et al.).** Self-attention with no recurrence, designed for translation. Nobody had yet used it as a general pretrained backbone.
- **Aug 2017: CoVe (McCann et al.).** Contextual vectors taken from the encoder of a _translation_ model. It showed contextual embeddings help downstream tasks, but needed parallel (supervised) data, which limits the scale.

## 2018: the breakthrough year

- **Jan 2018: ULMFiT (Howard & Ruder).** Pretrain an AWD-LSTM LM, fine-tune it on the target domain's text, then fine-tune a classifier. Its fine-tuning tricks (discriminative learning rates, slanted triangular schedules, gradual unfreezing) made full-model fine-tuning reliable. It's often underrated: it showed the pretrain → fine-tune recipe working in practice before GPT, with LSTMs.
- **Feb 2018: ELMo (Peters et al.).** Deep contextual features from a biLM, combined as a learned mix of layers. State of the art on six tasks. The **feature-based** approach.
- **Apr 2018: GLUE benchmark.** A shared multi-task benchmark, so everything after this point can be compared on a single score.
- **Jun 2018: GPT (Radford et al.).** Transformer decoder, LM pretraining on BooksCorpus, whole-model fine-tuning, input transformations instead of task-specific architectures. The **fine-tuning** approach, now on a Transformer.
- **Oct 2018: BERT (Devlin et al., Google).** Transformer _encoder_, a masked-LM objective for deep bidirectionality, plus next-sentence prediction. Big gains everywhere (GLUE 80.5). Within months it became the default backbone for NLP.
- **Nov 2018: Multilingual BERT.** One model trained on 104 Wikipedias. It transfers across languages zero-shot surprisingly well.

## 2019: splitting into three families

After BERT, research divided by architecture. The three branches have different objectives and different uses.

**Encoder-only (BERT descendants, for understanding tasks):**

- **Jan 2019: XLM (Lample & Conneau).** Cross-lingual pretraining that uses parallel data.
- **Jun 2019: XLNet.** Permutation LM: bidirectional context without [MASK] tokens, using Transformer-XL (Jan 2019) for long contexts.
- **Jul 2019: RoBERTa (Facebook).** Same architecture as BERT, but trained longer on more data with dynamic masking and no NSP. It showed BERT had been significantly undertrained, and that the training recipe matters as much as the architecture.
- **Sept 2019: ALBERT.** Parameter sharing and factorized embeddings to make models smaller.
- **Oct 2019: DistilBERT.** Knowledge distillation; about 40% smaller with about 97% of the performance.
- **Nov 2019: XLM-R, CamemBERT, FlauBERT** (and **AraBERT**, Feb 2020). Strong multilingual and language-specific models; monolingual BERTs appear for many languages.
- **Mar 2020: ELECTRA.** Replaced-token detection: a discriminator learns from _every_ token, not only the 15% masked ones. Much more compute-efficient.

**Decoder-only (the GPT line, for generation):**

- **Feb 2019: GPT-2.** 1.5B parameters, trained on WebText. The claim was that a big enough LM can do tasks _zero-shot_ when they're phrased as text. It was released in stages because of misuse concerns (full model in Nov 2019), which started the debate about responsible release.
- **Sept 2019: Megatron-LM (NVIDIA).** Model parallelism for training models with billions of parameters.

**Encoder–decoder (text-to-text):**

- **Oct 2019: T5 (Google).** Every task cast as text-to-text, trained on the C4 corpus, with a systematic comparison of objectives and architectures. The paper is essentially a survey of the field to that point.
- **Oct 2019: BART (Facebook).** Denoising autoencoder: corrupt the text, then reconstruct it. Strong at summarization.
- **May 2019: SuperGLUE.** GLUE was already saturated, at roughly human-level scores, so a harder benchmark replaced it.

## 2020 onward: scale becomes the main variable

- **Jan 2020: Scaling laws (Kaplan et al.).** LM loss falls as a smooth power law in parameters, data and compute. This turned "make it bigger" into an engineering plan you could predict.
- **May 2020: GPT-3.** 175B parameters. **Few-shot in-context learning**: no fine-tuning, just examples in the prompt. For many applications the fine-tuning step started to disappear.
- **Mar 2022: Chinchilla.** Corrected Kaplan: models had been undertrained on data, and tokens should scale together with parameters.
- **2022: InstructGPT (Jan) → ChatGPT (Nov).** Instruction tuning plus RLHF on top of a pretrained decoder. The decoder-only line wins as the general-purpose interface, and the encoder-only line becomes mainly the tool for embeddings, retrieval and classification.

## The threads running through it

1. **What gets pretrained.** First only the embedding layer (word2vec) → contextual features from a frozen network (CoVe, ELMo) → the whole network, fine-tuned (ULMFiT, GPT, BERT) → the whole network, used with no further training (GPT-3 prompting).
2. **Architecture.** RNN/LSTM → Transformer. The deciding factor was mostly that Transformers parallelize and scale, not that they're better at small sizes.
3. **Objective.** Left-to-right LM (GPT) vs. masked or denoising objectives (BERT, T5, ELECTRA). The masked objectives won on 2018–2020 understanding benchmarks. The left-to-right objective won long-term because it's natively generative and keeps improving with scale.
4. **Supervision.** Supervised transfer (CoVe from translation, InferSent from NLI) lost to self-supervision on raw text, because raw text is effectively unlimited.

One point worth taking from this: almost every 2018 idea existed in some form years earlier (Dai & Le in 2015, Collobert & Weston in 2008). 2018 is when these ideas were combined with enough data, compute and a scalable architecture to make them unambiguously work.

Here's a Mermaid timeline covering ELMo, GPT and BERT, all released in 2018:

```mermaid
timeline
    title The NLP Pretraining Revolution (2018)
    section Contextual Embeddings
        Feb 2018 : ELMo (AllenAI)
                 : Deep contextualized word representations
                 : Bidirectional LSTM language model
                 : Features fed into task-specific models
    section Generative Pretraining
        Jun 2018 : GPT (OpenAI)
                 : Transformer decoder, left-to-right
                 : Unsupervised pretraining + supervised fine-tuning
                 : One architecture adapted to many tasks
    section Bidirectional Transformers
        Oct 2018 : BERT (Google AI)
                 : Transformer encoder, deeply bidirectional
                 : Masked LM + Next Sentence Prediction
                 : State of the art on 11 NLP benchmarks
```

If you want to show what came next, here's an extended version:

```mermaid
timeline
    title The NLP Pretraining Revolution
    section 2018
        Feb 2018 : ELMo : Contextual embeddings from biLSTMs
        Jun 2018 : GPT : Transformer decoder + fine-tuning
        Oct 2018 : BERT : Bidirectional Transformer encoder, masked LM
    section 2019
        Feb 2019 : GPT-2 : 1.5B parameters, zero-shot transfer
        Jun 2019 : XLNet : Permutation language modeling
        Jul 2019 : RoBERTa : Robustly optimized BERT training
        Oct 2019 : T5 : Text-to-text framework for every task
    section 2020
        May 2020 : GPT-3 : 175B parameters, few-shot in-context learning
```

MLMs
MAE?
## 1. Training
## 2. Tuning
## 3. Reasoning
## 4. LLM Ops
