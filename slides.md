---
marp: true
theme: vibes
paginate: true
footer: BERT & its lineage
title: BERT and its lineage
---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: "" -->

# BERT and its lineage

## From word vectors to deep bidirectional Transformers

ELMo · GPT · BERT, and the fifteen years before them

---

<!-- _class: lead -->

# Disclaimer

## Viewer discretion is advised

The speaker is **not an expert** in this field. Every effort has been made to keep this presentation accurate, and it is still entirely possible that at some point I will start **lying my ass off** with total confidence.

Claims are believed accurate at time of writing. Dates, numbers, and attributions should be verified against the original papers before you go and cite any of this shit.

Questions are welcome. Correct answers are not guaranteed.

---

## Roadmap

1. **Prelude (2003–2014):** neural LMs and static embeddings
2. **Precursors (2015–2017):** pretraining more than the first layer
3. **2018:** ULMFiT, ELMo, GPT, and then BERT
4. **Inside BERT:** masked LM, NSP, fine-tuning
5. **After BERT:** three families, scale, and masked LMs that generate

> **The question behind all of it:** how much of the network can we learn from raw, unlabeled text, and reuse for every task?

---

<!-- _class: divider -->

# Part 1 · 2003–2014

## Prelude

Neural language models, and embeddings as a side effect of predicting words.

---

## Neural language models

- **2003: Bengio et al.**, *A Neural Probabilistic Language Model*
  - The first serious neural LM
  - Learns a word-embedding table *as a by-product* of predicting the next word
- **2008/2011: Collobert & Weston**, *NLP (almost) from Scratch*
  - Pretrains embeddings on unlabeled text, reuses them for POS, chunking, NER, SRL
  - An early statement of the **transfer-learning thesis**
- **2010: Mikolov's RNNLM**: recurrent LMs beat n-grams

<!--
Bengio 2003 is where "embeddings as a side effect of language modeling" starts. Collobert & Weston is the first to say: pretrain once, reuse across tasks.
-->

---

## Static embeddings go mainstream

- **Jan 2013: word2vec** (Mikolov et al.): skip-gram and CBOW
  - Cheap, scalable, and the famous *king − man + woman ≈ queen*
- **Oct 2014: GloVe** (Pennington et al.): global co-occurrence statistics
- Together they were the **default first layer** of NLP models until 2018

> **The limitation of the whole era:** each word gets *one* vector regardless of context (*bank* of a river = *bank* account), and only the **first layer** is pretrained. Everything above it starts from scratch for every task.

---

## Machinery that comes in handy later

- **Sept 2014: Seq2seq** (Sutskever et al.) and **attention** (Bahdanau et al.)
  - Not pretraining, but they set up the encoder–decoder and attention machinery
- **Aug 2015: Byte-pair encoding** for NMT (Sennrich et al.)
  - Subword tokenization; GPT adopts BPE (BERT uses its cousin WordPiece)
- **Jul 2016: fastText** (Bojanowski et al.)
  - Subword-aware static embeddings: rare words, morphology

---

<!-- _class: divider -->

# Part 2 · 2015–2017

## Precursors

Pretraining more than the embedding layer.

---

<!-- _class: dense -->

## The recipe, years early

- **Nov 2015: Dai & Le**, *Semi-supervised Sequence Learning*
  - Pretrain an LSTM as an LM (or autoencoder), then **fine-tune the whole network**
  - Conceptually the GPT recipe, three years early, at small scale. Little attention.
- **Feb 2016: Jozefowicz et al.**, *Exploring the Limits of Language Modeling*
  - Big char-CNN + LSTM LM on the 1B Word Benchmark: **ELMo's architectural ancestor**
- **Apr 2017: TagLM** (Peters et al.)
  - Concatenates pretrained biLM states into a tagger; big NER/chunking gains. **ELMo v0.**
- **Apr 2017: the "sentiment neuron"** (Radford et al.)
  - A byte-level LSTM trained only on Amazon reviews grows a single unit that tracks sentiment
  - OpenAI's evidence that unsupervised LMs learn useful features, **led directly to GPT**

---

## Two pieces fall into place in 2017

### Jun 2017: the Transformer (Vaswani et al.)
- Self-attention, no recurrence, designed for translation
- Nobody had yet used it as a **general pretrained backbone**

### Aug 2017: CoVe (McCann et al.)
- Contextual vectors from the encoder of a **translation** model
- Showed contextual embeddings help downstream, but needed parallel (supervised) data, which **limits scale**

---

<!-- _class: divider -->

# Part 3 · 2018

## The breakthrough year

Old ideas + enough data, compute, and a scalable architecture.

---

<!-- _class: timeline -->

## 2018 at a glance

1. **Jan** *ULMFiT* Pretrain → fine-tune works, with LSTMs
2. **Feb** *ELMo* Deep contextual features from a biLM
3. **Apr** *GLUE* One shared benchmark score
4. **Jun** *GPT* Transformer decoder + whole-model fine-tuning
5. **Oct** *BERT* Bidirectional encoder, masked LM
6. **Nov** *mBERT* 104 Wikipedias, zero-shot cross-lingual

> Two competing ways to use a pretrained model: **feature-based** (ELMo) vs. **fine-tuning** (ULMFiT, GPT, BERT).

---

## ULMFiT (Howard & Ruder, Jan 2018)

Three stages on an **AWD-LSTM**:

1. Pretrain a general-domain LM
2. Fine-tune the LM on the target domain's text
3. Fine-tune a classifier on top

Tricks that made full-model fine-tuning *reliable*:
- **Discriminative learning rates** (different LR per layer)
- **Slanted triangular** LR schedule
- **Gradual unfreezing**, top layer first

> Often underrated: the pretrain → fine-tune recipe working in practice **before GPT**.

---

## ELMo (Peters et al., Feb 2018)

**E**mbeddings from **L**anguage **Mo**dels: AllenAI

- A **biLM**: a forward LSTM LM and a backward LSTM LM, char-CNN inputs
- A word's representation is a **function of the whole sentence**
- Downstream models use a **learned, task-specific mix of all layers**
  - Lower layers ≈ syntax, higher layers ≈ semantics
- State of the art on **six tasks**

> **Feature-based:** the biLM is frozen; its vectors are fed into a task-specific model.
> **Catch:** the two directions are trained *separately* and only concatenated: bidirectional, but **shallow**.

---

## GPT (Radford et al., Jun 2018)

*Improving Language Understanding by Generative Pre-Training*: OpenAI

- **Transformer decoder**, left-to-right LM pretraining on BooksCorpus
- Then **fine-tune the whole model** on each task
- **Input transformations** instead of task-specific architectures
  - Entailment, similarity, multiple choice → one token sequence with delimiters

> **Fine-tuning approach**, now on a Transformer: one architecture adapted to many tasks.
> **Catch:** strictly **left-to-right**; every token only sees its past.

---

## Aside: causal language modeling

Factor the sequence with the chain rule:

$$p(x_1, \dots, x_n) = \prod_{i=1}^{n} p(x_i \mid x_1, \dots, x_{i-1})$$

- **Why "causal":** a triangular **attention mask** stops position *i* attending to positions after *i*: information flows only past → future
- "Autoregressive" comes from 1920s time series (Yule, Walker); next-symbol prediction from **Shannon (1948/1951)**
- The **CLM** vs **MLM** naming: XLM (Lample & Conneau, 2019)

Exact likelihood, every token is a target, natively generative. But **one direction only**.

---

## The gap BERT fills

| | Contextual | Deep | Bidirectional | Fine-tuned |
|---|---|---|---|---|
| word2vec / GloVe | ✗ | ✗ | – | ✗ |
| CoVe | ✓ | ✓ | ✓ | ✗ (needs parallel data) |
| ELMo | ✓ | ✓ | shallow (concat) | ✗ (features) |
| GPT | ✓ | ✓ | ✗ (left-to-right) | ✓ |
| **BERT** | ✓ | ✓ | **✓ at every layer** | ✓ |

> A standard LM can't just "look both ways": each word would trivially **see itself**. BERT needs a different objective.

---

<!-- _class: divider -->

# Part 4 · Oct 2018

## Inside BERT

**B**idirectional **E**ncoder **R**epresentations from **T**ransformers (Devlin et al., Google)

---

## Masked language modeling

- Randomly hide **15%** of tokens, predict them from context on **both sides**
  - Of those: 80% → `[MASK]`, 10% → random token, 10% unchanged
  - So the model can't rely on `[MASK]`, which never appears at fine-tuning time
- Bidirectional at **every layer**, which a left-to-right LM can't be

```text
my dog is [MASK] and fluffy   →   predict: "cute"
```

> **Old idea, new use:** this is the *Cloze task*, a reading-comprehension test from psycholinguistics (**Taylor, 1953**). BERT gave it the name "masked LM".

---

## Next sentence prediction & input format

```text
[CLS] the man went to the store [SEP] he bought milk [SEP]   → IsNext
[CLS] the man went to the store [SEP] penguins are birds [SEP] → NotNext
```

- **NSP:** 50% real next sentence, 50% random. Meant to teach sentence-pair relations (QA, NLI)
- Input = token + **segment** (A/B) + **position** embeddings, WordPiece vocabulary
- `[CLS]` output is the summary vector for classification

> Spoiler: **RoBERTa** (2019) dropped NSP and did better.

---

## Architecture & training

| | BERT-Base | BERT-Large |
|---|---|---|
| Layers | 12 | 24 |
| Hidden size | 768 | 1024 |
| Attention heads | 12 | 16 |
| Parameters | 110M | 340M |

- **Transformer encoder** only: no causal mask, every position attends to every position
- Pretrained on **BooksCorpus + English Wikipedia** (~3.3B words)
- Base was sized to match GPT for a fair comparison

---

## Fine-tuning and results

- Add **one output layer**, fine-tune **everything**, a few epochs
  - Classification: on `[CLS]` · Tagging: on each token · QA: start/end span pointers
- State of the art on **11 NLP tasks**; **GLUE 80.5**
- Within months, the **default backbone** for NLP

### Nov 2018: Multilingual BERT
- One model, 104 Wikipedias, no parallel data
- Transfers across languages **zero-shot** surprisingly well

---

## ELMo vs GPT vs BERT

| | ELMo | GPT | BERT |
|---|---|---|---|
| Released | Feb 2018 | Jun 2018 | Oct 2018 |
| Backbone | biLSTM | Transformer decoder | Transformer encoder |
| Objective | 2 one-way LMs | left-to-right LM | masked LM + NSP |
| Context | shallow bidirectional | left only | deep bidirectional |
| Transfer | frozen features | fine-tune all | fine-tune all |
| Strength | drop-in features | generation | understanding |

---

<!-- _class: divider -->

# Part 5 · 2019 →

## After BERT

Three families, then scale.

---

<!-- _class: dense -->

## 2019: three families

### Encoder-only: understanding
- **XLNet** (Jun): permutation LM, bidirectional context **without** `[MASK]`
- **RoBERTa** (Jul): same model, longer training, more data, dynamic masking, no NSP. *BERT was undertrained.*
- **ALBERT** (Sept) parameter sharing · **DistilBERT** (Oct) ~40% smaller, ~97% performance
- **ELECTRA** (Mar 2020): replaced-token detection, learns from **every** token, not just 15%

### Decoder-only: generation
- **GPT-2** (Feb): 1.5B parameters, **zero-shot** tasks phrased as text

### Encoder–decoder: text-to-text
- **T5** (Oct): every task as text-to-text · **BART** (Oct): denoising autoencoder

---

## 2020 →: scale becomes the main variable

- **Jan 2020: Scaling laws** (Kaplan et al.): loss falls as a smooth power law in parameters, data, compute
- **May 2020: GPT-3**: 175B parameters, **few-shot in-context learning**; no fine-tuning at all
- **Mar 2022: Chinchilla**: models were undertrained on data
- **2022: InstructGPT → ChatGPT**: instruction tuning + RLHF on a decoder

> The **decoder-only** line wins as the general-purpose interface. The **encoder-only** line becomes the tool for **embeddings, retrieval, classification**.

---

## Epilogue: masked LMs learn to generate

BERT's weakness: it fills in ~15% of tokens and **can't write from nothing**.

- **MDLM** (Sahoo et al., NeurIPS 2024): masking as a **discrete diffusion** process
  - Loss = a weighted average of MLM losses over **every masking ratio 0% → 100%**
  - A proper likelihood bound: a BERT-style model with **principled generation**
- **LLaDA** (Nie et al., Feb 2025): scaled to **8B**, competitive with LLaMA3 8B
  - Generates by **iterative parallel unmasking**, any order
  - No built-in direction, so it sidesteps the **reversal curse**

> The Cloze task, 1953 → BERT, 2018 → a full generative LLM, 2025.

---

## The threads running through it

1. **What gets pretrained:** embedding layer (word2vec) → frozen contextual features (CoVe, ELMo) → whole network, fine-tuned (ULMFiT, GPT, BERT) → whole network, just prompted (GPT-3)
2. **Architecture:** RNN/LSTM → Transformer, mostly because it *parallelizes and scales*
3. **Objective:** left-to-right (GPT) vs masked / denoising (BERT, T5, ELECTRA). Masked won 2018–2020 benchmarks; left-to-right won long-term
4. **Supervision:** supervised transfer (CoVe, InferSent) lost to self-supervision on raw text, which is effectively unlimited

---

<!-- _class: lead -->
<!-- _footer: "" -->

# Takeaway

## Almost every 2018 idea existed years earlier

Dai & Le, 2015 · Collobert & Weston, 2008 · Cloze, 1953

2018 is when they met **data, compute, and a scalable architecture**.
