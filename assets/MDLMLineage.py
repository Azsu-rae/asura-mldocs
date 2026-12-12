from manim import *
from manim_slides import Slide

# Render:  manim-slides render MDLMLineage.py MDLMLineage
# Present: manim-slides MDLMLineage

CLEAN = BLUE_D      # visible / clean token
MASKC = GREY_D      # [MASK] token
PRED = GREEN_D      # freshly predicted token
ACCENT = YELLOW


# ---------------------------------------------------------------- helpers
def tok(word, color=CLEAN, w=1.25, h=0.55, fs=20):
    box = RoundedRectangle(corner_radius=0.08, width=w, height=h,
                           stroke_color=WHITE, stroke_width=1.5,
                           fill_color=color, fill_opacity=0.85)
    lab = Text(word, font_size=fs)
    if lab.width > w - 0.15:
        lab.scale_to_fit_width(w - 0.15)
    lab.move_to(box)
    return VGroup(box, lab)


def masked(**kw):
    return tok("[MASK]", MASKC, **kw)


def token_row(words, colors=None, **kw):
    colors = colors or [MASKC if w == "[MASK]" else CLEAN for w in words]
    return VGroup(*[tok(w, c, **kw) for w, c in zip(words, colors)]).arrange(RIGHT, buff=0.1)


def bullet_list(items, fs=26, width=12.5, buff=0.28):
    """Items starting with two spaces become sub-bullets."""
    g = VGroup()
    for it in items:
        sub = it.startswith("  ")
        g.add(Text(("–  " if sub else "•  ") + it.strip(), font_size=fs - 4 if sub else fs))
    g.arrange(DOWN, aligned_edge=LEFT, buff=buff)
    for t, it in zip(g, items):
        if it.startswith("  "):
            t.shift(RIGHT * 0.5)
    if g.width > width:
        g.scale_to_fit_width(width)
    return g


def text_table(rows, header, fs=22, max_w=12.5, max_h=4.8):
    t = Table(rows,
              col_labels=[Text(h, font_size=fs, weight=BOLD) for h in header],
              element_to_mobject=lambda s, **kw: Text(s, font_size=fs),
              include_outer_lines=True,
              line_config={"stroke_width": 1.5},
              h_buff=0.5, v_buff=0.3)
    if t.width > max_w:
        t.scale_to_fit_width(max_w)
    if t.height > max_h:
        t.scale_to_fit_height(max_h)
    return t


def labelled_box(label, w=2.8, h=0.8, color=BLUE_D, fs=26):
    box = RoundedRectangle(corner_radius=0.15, width=w, height=h,
                           stroke_color=color, fill_color=color, fill_opacity=0.25)
    return VGroup(box, Text(label, font_size=fs, weight=BOLD).move_to(box))


class MDLMLineage(Slide):
    # ------------------------------------------------------------ utilities
    def page(self, title):
        """Clear the screen and put a new title at the top."""
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects])
        h = Text(title, font_size=36, weight=BOLD).to_edge(UP)
        self.play(Write(h))
        return h

    def reveal(self, group, shift=RIGHT * 0.2):
        """Show the items of a group one by one, pausing between them."""
        for i, item in enumerate(group):
            if i:
                self.next_slide()
            self.play(FadeIn(item, shift=shift))

    def section_card(self, number, name, subtitle, meta):
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects])
        n = Text(number, font_size=30, color=ACCENT)
        t = Text(name, font_size=64, weight=BOLD)
        s = Text(subtitle, font_size=28)
        m = Text(meta, font_size=22, color=GREY_B)
        g = VGroup(n, t, s, m).arrange(DOWN, buff=0.35)
        self.play(FadeIn(n), Write(t))
        self.play(FadeIn(s, shift=UP * 0.2), FadeIn(m, shift=UP * 0.2))
        self.next_slide()

    # ------------------------------------------------------------ main
    def construct(self):
        self.intro()
        self.mdlm()
        self.llada()
        self.llada_moe()
        self.connections()

    # ============================================================ intro
    def intro(self):
        title = Text("MDLM → LLaDA → LLaDA-MoE", font_size=56, weight=BOLD)
        sub = Text("One line of work on masked diffusion language models", font_size=28, color=GREY_B)
        VGroup(title, sub).arrange(DOWN, buff=0.4)
        self.play(Write(title))
        self.play(FadeIn(sub, shift=UP * 0.2))
        self.next_slide()

        self.page("Three papers")
        tab = text_table(
            [["MDLM", "Sahoo et al., Cornell\nNeurIPS 2024", "the objective:\nmasked diffusion = mixture of MLM losses", "~110M"],
             ["LLaDA", "Nie et al., Renmin + Ant\nNeurIPS 2025", "the paradigm:\ndiffusion can replace AR for a real LLM", "8B dense"],
             ["LLaDA-MoE", "Zhu et al., Renmin + Ant\nSep 2025", "the architecture:\nsparse MoE works with the same loss", "7B total\n~1.4B active"]],
            ["Paper", "Authors / venue", "Main contribution", "Scale"], fs=20,
        ).next_to(UP * 2.6, DOWN, buff=0.4)
        self.play(Create(tab.get_horizontal_lines()), Create(tab.get_vertical_lines()),
                  FadeIn(tab.get_col_labels()))
        for r in range(1, 4):
            self.next_slide()
            self.play(FadeIn(tab.get_rows()[r], shift=RIGHT * 0.2))
        self.next_slide()

    # ============================================================ MDLM
    def mdlm(self):
        self.section_card("1.", "MDLM", "Simple and Effective Masked Diffusion Language Models",
                          "Sahoo et al. · Cornell · NeurIPS 2024 · arXiv:2406.07524")

        # ---- problem
        h = self.page("The problem")
        items = bullet_list([
            "Diffusion works very well for images…",
            "…but on text it trailed autoregressive (AR) models by a wide margin in perplexity",
            "Earlier discrete diffusion (D3PM, SEDD) supported general corruption processes",
            "  transition matrices + continuous-time Markov chain theory",
            "  complex, numerically fragile, noisy to train",
        ]).next_to(h, DOWN, buff=0.7)
        self.reveal(items)
        self.next_slide()
        idea = Text("Key idea: use only one kind of noise, masking (the \"absorbing state\"),\n"
                    "and simplify the maths as far as it goes.",
                    font_size=26, color=ACCENT, t2c={"masking": ACCENT}).to_edge(DOWN, buff=0.6)
        self.play(Write(idea))
        self.next_slide()

        # ---- forward process (animated)
        h = self.page("Forward process: masking")
        eq = MathTex(r"q(z_t \mid x) = \mathrm{Cat}\big(z_t;\ \alpha_t\, x + (1-\alpha_t)\, m\big)",
                     font_size=40).next_to(h, DOWN, buff=0.5)
        self.play(Write(eq))
        expl = Text("each token becomes [MASK] with probability 1 − αₜ  ·  t: 0 (clean) → 1 (fully masked)",
                    font_size=22, color=GREY_B).next_to(eq, DOWN, buff=0.3)
        self.play(FadeIn(expl))
        self.next_slide()

        words = ["The", "cat", "sat", "on", "the", "mat", "."]
        r = token_row(words).shift(DOWN * 0.6)
        t_lab = Text("t = 0.00", font_size=30).next_to(r, DOWN, buff=0.6)
        self.play(FadeIn(r, lag_ratio=0.1), FadeIn(t_lab))
        order = [[1, 5], [3, 6], [0, 2], [4]]  # tokens masked in each step
        for k, idxs in enumerate(order, start=1):
            new_t = Text(f"t = {k / len(order):.2f}", font_size=30).move_to(t_lab)
            self.play(*[Transform(r[i], masked().move_to(r[i])) for i in idxs],
                      Transform(t_lab, new_t), run_time=0.8)
        note = Text("a masked token stays masked", font_size=24, color=ACCENT).next_to(t_lab, DOWN, buff=0.35)
        self.play(FadeIn(note))
        self.next_slide()

        # ---- reverse process: SUBS
        h = self.page("Reverse process: SUBS parameterization")
        zin = token_row(["The", "[MASK]", "sat", "[MASK]", "the", "[MASK]"]).shift(UP * 1.3)
        net = labelled_box("network  x_θ(z_t)", w=5, h=0.8, color=PURPLE, fs=24)
        net.next_to(zin, DOWN, buff=0.5)
        out_words = ["The", "cat", "sat", "on", "the", "mat"]
        zout = token_row(out_words, [CLEAN, PRED, CLEAN, PRED, CLEAN, PRED]).next_to(net, DOWN, buff=0.5)
        zl = Text("z_t", font_size=24).next_to(zin, LEFT)
        xl = Text("predicted x", font_size=24).next_to(zout, LEFT)
        self.play(FadeIn(zin), FadeIn(zl))
        self.play(FadeIn(net, shift=DOWN * 0.2))
        self.play(LaggedStart(*[TransformFromCopy(zin[i], zout[i]) for i in range(6)], lag_ratio=0.15),
                  FadeIn(xl))
        self.next_slide()

        c1 = Text("① Zero masking probabilities: the [MASK] logit is set to −∞,\n"
                  "     so the model never predicts a mask", font_size=22)
        c2 = Text("② Carry-over unmasking: tokens already visible are copied through unchanged",
                  font_size=22)
        cons = VGroup(c1, c2).arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(c1, shift=UP * 0.2), *[Indicate(zout[i], color=PRED) for i in (1, 3, 5)])
        self.next_slide()
        self.play(FadeIn(c2, shift=UP * 0.2),
                  *[Indicate(VGroup(zin[i], zout[i]), color=CLEAN) for i in (0, 2, 4)])
        self.next_slide()

        # ---- Rao-Blackwellized ELBO
        h = self.page("Rao-Blackwellized ELBO")
        txt = Text("The SUBS constraints make many terms of the D3PM bound exactly 0\n"
                   "→ a tighter bound with lower variance. In continuous time:",
                   font_size=24).next_to(h, DOWN, buff=0.5)
        self.play(FadeIn(txt))
        elbo = MathTex(r"\mathcal{L}^\infty_{\text{NELBO}} = \mathbb{E}_q \int_0^1",
                       r"\frac{\alpha'_t}{1-\alpha_t}",
                       r"\sum_\ell \log \langle x^\ell_\theta(z^{1:L}_t, t),\ x^\ell \rangle",
                       r"\, dt", font_size=42).next_to(txt, DOWN, buff=0.5)
        self.play(Write(elbo))
        self.next_slide()
        b1 = Brace(elbo[1], DOWN, color=ACCENT)
        b1t = Text("weight", font_size=22, color=ACCENT).next_to(b1, DOWN)
        b2 = Brace(elbo[2], DOWN, color=BLUE)
        b2t = Text("MLM loss at mask rate t", font_size=22, color=BLUE).next_to(b2, DOWN)
        self.play(GrowFromCenter(b1), FadeIn(b1t), GrowFromCenter(b2), FadeIn(b2t))
        concl = Text("→ a weighted average of BERT-style MLM losses over random mask rates.\n"
                     "   The weighting turns BERT-like encoders into proper generative models.",
                     font_size=24, color=ACCENT).next_to(VGroup(b1t, b2t), DOWN, buff=0.5)
        self.play(Write(concl))
        self.next_slide()
        inv = VGroup(
            Text("Noise-schedule invariance:", font_size=24, weight=BOLD),
            MathTex(r"\gamma = \log(1-\alpha_t)", font_size=34),
            Text("⇒ the loss does not depend on the shape of αₜ", font_size=24),
        ).arrange(RIGHT, buff=0.3).to_edge(DOWN, buff=0.4)
        if inv.width > 12.5:
            inv.scale_to_fit_width(12.5)
        self.play(FadeIn(inv, shift=UP * 0.2))
        self.next_slide()

        # ---- engineering + sampling
        h = self.page("Engineering also mattered")
        items = bullet_list([
            "DiT backbone with rotary embeddings",
            "Larger tokenizers (D3PM's 8k vocabulary hurt)",
            "Numerically stable loss computed only over masked positions",
            "Low-discrepancy sampling of t",
        ]).next_to(h, DOWN, buff=0.8)
        self.reveal(items)
        self.next_slide()

        h = self.page("Sampling")
        items = bullet_list([
            "Ancestral sampling",
            "  if x_θ is not conditioned on time, a step that unmasks nothing",
            "  can reuse the cached output → skips a network call",
            "Semi-autoregressive (SAR) generation: text of any length",
        ]).next_to(h, DOWN, buff=0.5)
        self.reveal(items)
        self.next_slide()

        # SAR animation: the end of the previous block becomes the prefix of the next
        kw = dict(w=0.7, fs=15)
        blocks = VGroup()
        texts = [["Once", "upon", "a", "time", "there"],
                 ["was", "a", "small", "red", "fox"],
                 ["who", "lived", "in", "the", "woods"]]
        slots = VGroup(*[token_row(["[MASK]"] * 5, **kw) for _ in texts]).arrange(RIGHT, buff=0.3)
        slots.move_to(DOWN * 1.8)
        prev = None
        for b, ws in enumerate(texts):
            blk = slots[b]
            filled = token_row(ws, [PRED] * 5, **kw).move_to(blk)
            frame = SurroundingRectangle(blk, color=ACCENT, buff=0.08)
            lab = Text(f"block {b + 1}", font_size=18, color=ACCENT).next_to(frame, DOWN, buff=0.15)
            self.play(FadeIn(blk), Create(frame), FadeIn(lab), run_time=0.6)
            if prev is not None:
                arr = CurvedArrow(prev.get_top() + UP * 0.1, blk.get_top() + UP * 0.1,
                                  angle=-PI / 3, color=GREY_B)
                self.play(Create(arr), run_time=0.5)
            self.play(Transform(blk, filled), run_time=0.8)
            self.play(*[b_.animate.set_fill(CLEAN) for b_ in [t[0] for t in blk]], run_time=0.3)
            prev = blk
            blocks.add(blk)
        cap = Text("previous block = prefix (context) for the next one", font_size=22,
                   color=GREY_B).next_to(blocks, DOWN, buff=0.7)
        self.play(FadeIn(cap))
        self.next_slide()

        # ---- results
        h = self.page("MDLM results")
        tab = text_table(
            [["LM1B, 33B tokens", "22.32", "≤ 27.04", "SEDD: ≤ 32.79"],
             ["LM1B, 327B tokens", "20.86", "≤ 23.00", ""],
             ["OpenWebText, 262B tokens", "17.54", "≤ 23.21", "SEDD: ≤ 24.10"]],
            ["Dataset", "AR perplexity", "MDLM perplexity bound", "Notes"], fs=22,
        ).next_to(h, DOWN, buff=0.5)
        self.play(FadeIn(tab))
        self.next_slide()
        items = bullet_list([
            "Zero-shot, MDLM beats AR on Lambada and on scientific papers (out of domain)",
            "Fine-tuning BERT with the MDLM loss makes it generative:\n"
            "C4 perplexity bound 78 → 35, with no loss on GLUE",
            "The method also works on DNA sequences",
        ], fs=24).next_to(tab, DOWN, buff=0.5)
        self.reveal(items)
        self.next_slide()

    # ============================================================ LLaDA
    def llada(self):
        self.section_card("2.", "LLaDA", "Large Language Diffusion Models",
                          "Nie et al. · Renmin + Ant Group · NeurIPS 2025 · arXiv:2502.09992")

        h = self.page("The question")
        q = Text("Do core LLM abilities need autoregression?", font_size=34, color=ACCENT)
        abil = Text("scaling  ·  in-context learning  ·  instruction following", font_size=26, color=GREY_B)
        VGroup(q, abil).arrange(DOWN, buff=0.3).next_to(h, DOWN, buff=0.8)
        self.play(Write(q))
        self.play(FadeIn(abil))
        self.next_slide()
        ans = Text("The paper argues they come from the generative modeling principle:",
                   font_size=26).next_to(abil, DOWN, buff=0.8)
        mle = MathTex(r"\max_\theta\ \mathbb{E}\,\log p_\theta(x)", font_size=48).next_to(ans, DOWN, buff=0.4)
        no = Text("…not from the left-to-right factorization itself", font_size=26,
                  color=GREY_B).next_to(mle, DOWN, buff=0.4)
        self.play(FadeIn(ans))
        self.play(Write(mle))
        self.play(FadeIn(no))
        self.next_slide()

        # ---- objective
        h = self.page("Objective: MDLM with a linear schedule")
        sched = MathTex(r"\alpha_t = 1 - t", r"\quad\Rightarrow\quad",
                        r"\frac{\alpha'_t}{1-\alpha_t} = -\frac{1}{t}", font_size=42).next_to(h, DOWN, buff=0.5)
        self.play(Write(sched))
        self.next_slide()
        loss = MathTex(r"\mathcal{L}(\theta) = -\mathbb{E}_{t, x_0, x_t}\left[",
                       r"\frac{1}{t}",
                       r"\sum_{i=1}^{L} \mathbf{1}[x_t^i = M]\,\log p_\theta(x_0^i \mid x_t)\right]",
                       r"\ \geq\ -\mathbb{E}\log p_\theta(x_0)", font_size=36).next_to(sched, DOWN, buff=0.6)
        if loss.width > 13:
            loss.scale_to_fit_width(13)
        self.play(Write(loss))
        self.next_slide()
        box = SurroundingRectangle(loss[1], color=ACCENT)
        self.play(Create(box))
        cmp = VGroup(
            Text("vs BERT:  fixed mask ratio (15%)  —  LLaDA samples t ~ U[0, 1]", font_size=24),
            Text("vs MaskGIT:  no 1/t term  →  not tied to likelihood", font_size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(loss, DOWN, buff=0.7)
        self.reveal(cmp)
        self.next_slide()

        # ---- recipe: pre-training
        h = self.page("Recipe: pre-training")
        items = bullet_list([
            "8B transformer with no causal mask, LLaMA3-like",
            "Vanilla multi-head attention instead of GQA",
            "  there is no KV cache to save anyway",
            "2.3T tokens, 0.13M H800 GPU-hours, 4096 context",
            "1% of samples get a random length",
            "Warmup-Stable-Decay learning-rate schedule",
        ]).next_to(h, DOWN, buff=0.6)
        self.reveal(items)
        self.next_slide()

        # ---- recipe: SFT (visual)
        h = self.page("Recipe: SFT")
        kw = dict(w=1.05, fs=17)
        prompt = token_row(["What", "is", "2+2", "?"], **kw)
        resp = token_row(["[MASK]", "[MASK]", "[MASK]", "[MASK]", "[MASK]"], **kw)
        seq = VGroup(prompt, resp).arrange(RIGHT, buff=0.35).shift(UP * 0.6)
        pb = Brace(prompt, UP)
        pl = Text("prompt: stays clean", font_size=20, color=CLEAN).next_to(pb, UP)
        rb = Brace(resp, UP)
        rl = Text("response: masked", font_size=20, color=GREY_B).next_to(rb, UP)
        self.play(FadeIn(prompt), GrowFromCenter(pb), FadeIn(pl))
        self.play(FadeIn(resp), GrowFromCenter(rb), FadeIn(rl))
        self.next_slide()
        target = token_row(["It", "is", "4", "|EOS|", "|EOS|"], [PRED, PRED, PRED, RED_D, RED_D], **kw).move_to(resp)
        self.play(Transform(resp, target))
        eos = Text("short responses padded with |EOS|, trained as normal tokens\n"
                   "→ the model learns its own response length",
                   font_size=22, color=RED_B).next_to(seq, DOWN, buff=0.6)
        self.play(FadeIn(eos))
        info = Text("same loss on prompt–response pairs · 4.5M pairs", font_size=22,
                    color=GREY_B).next_to(eos, DOWN, buff=0.5)
        self.play(FadeIn(info))
        self.next_slide()

        # ---- sampling (animated)
        h = self.page("Sampling: predict all, re-mask the least confident")
        prompt_t = Text("Prompt: “What is the capital of France?”", font_size=24,
                        color=GREY_B).next_to(h, DOWN, buff=0.6)
        resp = token_row(["[MASK]"] * 6).shift(UP * 0.4)
        t_lab = Text("t = 1", font_size=26).next_to(resp, LEFT, buff=0.4)
        self.play(FadeIn(prompt_t), FadeIn(resp), FadeIn(t_lab))
        self.next_slide()

        steps = [
            {0: ("Paris", .92), 1: ("is", .55), 2: ("a", .31), 3: ("city", .28), 4: ("in", .40), 5: ("France", .88)},
            {1: ("is", .86), 2: ("the", .47), 3: ("capital", .91), 4: ("in", .35)},
            {2: ("the", .97), 4: ("of", .95)},
        ]
        t_vals = ["2/3", "1/3", "0"]
        for k, preds in enumerate(steps):
            new = {i: tok(w, PRED).move_to(resp[i]) for i, (w, _) in preds.items()}
            confs = VGroup(*[Text(f"{c:.2f}", font_size=18, color=ACCENT).next_to(resp[i], DOWN, buff=0.15)
                             for i, (_, c) in preds.items()])
            self.play(*[Transform(resp[i], m) for i, m in new.items()], FadeIn(confs))
            self.next_slide()
            n_remask = len(preds) - 2
            ranked = sorted(preds, key=lambda i: preds[i][1])
            remask, keep = ranked[:n_remask], ranked[n_remask:]
            anims = [Transform(resp[i], masked().move_to(resp[i])) for i in remask]
            anims += [resp[i][0].animate.set_fill(CLEAN) for i in keep]
            new_t = Text(f"t = {t_vals[k]}", font_size=26).move_to(t_lab)
            self.play(*anims, FadeOut(confs), Transform(t_lab, new_t))
            if k < len(steps) - 1:
                self.next_slide()
        notes = bullet_list([
            "Re-mask a fraction s/t of the predictions: the lowest-confidence ones",
            "The number of steps trades quality against speed",
            "AR and block sampling also work without retraining; pure diffusion scored best",
        ], fs=22).to_edge(DOWN, buff=0.5)
        self.next_slide()
        self.reveal(notes)
        self.next_slide()

        # ---- likelihood eval + results
        h = self.page("Likelihood evaluation & scaling")
        items = bullet_list([
            "Likelihood evaluation: a lower-variance variant that masks exactly l ~ U{1..L} tokens",
            "Scales comparably to self-trained AR baselines up to 10²³ FLOPs (MMLU, GSM8K, …)",
            "LLaDA 8B Base beats LLaMA2 7B, roughly on par with LLaMA3 8B",
            "Compatible with classifier-free guidance (CFG)",
            "  not used in the main results, to keep the comparison with AR fair",
        ], fs=24).next_to(h, DOWN, buff=0.7)
        self.reveal(items)
        self.next_slide()

        h = self.page("The reversal curse (poem line completion)")
        tab = text_table(
            [["GPT-4o", "82.7", "34.3"],
             ["Qwen2.5-7B Instruct", "75.9", "38.0"],
             ["LLaDA-8B Instruct", "51.8", "45.6"]],
            ["Model", "Forward", "Reversal"], fs=26,
        ).next_to(h, DOWN, buff=0.6)
        self.play(FadeIn(tab))
        self.next_slide()
        hl = SurroundingRectangle(tab.get_entries((4, 3)), color=ACCENT, buff=0.12)
        self.play(Create(hl), tab.get_entries((4, 3)).animate.set_color(ACCENT))
        msg = Text("No built-in direction → about as good both ways", font_size=26,
                   color=ACCENT).next_to(tab, DOWN, buff=0.6)
        self.play(Write(msg))
        self.next_slide()

    # ============================================================ LLaDA-MoE
    def llada_moe(self):
        self.section_card("3.", "LLaDA-MoE", "A Sparse MoE Diffusion Language Model",
                          "Zhu et al. · Renmin + Ant Group · Sep 2025 · arXiv:2509.24389")

        h = self.page("The question")
        q = Text("MoE is standard in AR LLMs.\nDoes it work for MDMs pre-trained from scratch?",
                 font_size=32, color=ACCENT).next_to(h, DOWN, buff=0.7)
        q2 = Text("(the authors report no earlier work had done this)", font_size=22,
                  color=GREY_B).next_to(q, DOWN, buff=0.3)
        self.play(Write(q))
        self.play(FadeIn(q2))
        self.next_slide()
        unch = Text("What's unchanged", font_size=28, weight=BOLD).next_to(q2, DOWN, buff=0.7)
        items = bullet_list([
            "Pre-training loss (their Eq. 2) and SFT loss (their Eq. 5) are LLaDA's",
            "Sampling: mask-predict with low-confidence remasking,\nrun semi-autoregressively by default",
        ], fs=24).next_to(unch, DOWN, buff=0.4)
        self.play(FadeIn(unch))
        self.reveal(items)
        self.next_slide()

        # ---- architecture + routing visual
        h = self.page("Architecture")
        items = bullet_list([
            "16 layers, hidden dim 2048, 16 heads",
            "64 experts, 8 active per token",
            "  (the Figure 2 caption says top-2)",
            "7B non-embedding params, 1.4B active",
            "RMSNorm, SwiGLU, RoPE, QK-layernorm",
        ], fs=22, width=6).to_edge(LEFT, buff=0.6).shift(UP * 0.6)
        self.reveal(items)
        self.next_slide()

        grid = VGroup(*[Square(0.34, stroke_width=1, stroke_color=GREY_B, fill_color=GREY_D, fill_opacity=0.5)
                        for _ in range(64)]).arrange_in_grid(8, 8, buff=0.06)
        grid.to_edge(RIGHT, buff=0.8).shift(UP * 0.3)
        glab = Text("64 experts", font_size=20, color=GREY_B).next_to(grid, UP, buff=0.15)
        h_t = tok("hₜ", CLEAN, w=0.8).next_to(grid, LEFT, buff=1.6).shift(UP * 0.4)
        router = labelled_box("router", w=1.2, h=0.55, color=ORANGE, fs=18).next_to(h_t, DOWN, buff=0.5)
        self.play(FadeIn(grid), FadeIn(glab), FadeIn(h_t))
        self.play(FadeIn(router), Create(Arrow(h_t.get_bottom(), router.get_top(), buff=0.05, stroke_width=3)))
        active = [3, 10, 17, 28, 35, 44, 50, 61]
        arrows = VGroup(*[Line(router.get_right(), grid[i].get_center(), stroke_width=1.5, color=ORANGE)
                          for i in active])
        self.play(LaggedStart(*[Create(a) for a in arrows], lag_ratio=0.1),
                  *[grid[i].animate.set_fill(ORANGE, 0.9) for i in active])
        self.next_slide()
        self.play(FadeOut(arrows))
        route = MathTex(r"o_t = \sum_{i \in \mathrm{Top}k} p_{t,i}\, E_i(h_t)", font_size=36)
        route.next_to(grid, DOWN, buff=0.4)
        losses = Text("+ load-balancing loss (0.01) + router z-loss (0.001)", font_size=20,
                      color=GREY_B).next_to(route, DOWN, buff=0.2)
        if losses.get_right()[0] > 6.9:
            losses.shift(LEFT * (losses.get_right()[0] - 6.9))
        self.play(Write(route))
        self.play(FadeIn(losses))
        self.next_slide()

        # ---- training stages
        h = self.page("Training: about 20T tokens")
        tab = text_table(
            [["Pretrain 1", "10T", "mixed corpus"],
             ["Pretrain 2", "10T", "reweighted toward math and code"],
             ["Anneal 1", "500B", "high-quality text"],
             ["Anneal 2", "500B", "context 4k → 8k, RoPE base 10k → 50k"],
             ["SFT", "—", "samples capped at 4k (padding to 8k with EOS hurt)"]],
            ["Stage", "Tokens", "Notes"], fs=22,
        ).next_to(h, DOWN, buff=0.5)
        self.play(Create(tab.get_horizontal_lines()), Create(tab.get_vertical_lines()),
                  FadeIn(tab.get_col_labels()))
        rows = tab.get_rows()
        for r in range(1, 6):
            if r > 1:
                self.next_slide()
            self.play(FadeIn(rows[r], shift=RIGHT * 0.2))
        self.next_slide()

        # ---- variable length + multi-turn SFT
        h = self.page("Variable-length training & multi-turn SFT")
        full = Rectangle(width=9, height=0.4, fill_color=CLEAN, fill_opacity=0.8, stroke_width=1)
        full_l = Text("4096 tokens (99% of steps)", font_size=20).next_to(full, UP, buff=0.1)
        cut = Rectangle(width=3.2, height=0.4, fill_color=PRED, fill_opacity=0.8, stroke_width=1)
        cut.next_to(full, DOWN, buff=0.7, aligned_edge=LEFT)
        cut_l = Text("ℓ ∈ [8, 4096] (1% of steps)", font_size=20).next_to(cut, RIGHT, buff=0.3)
        vl = VGroup(full, full_l, cut, cut_l).next_to(h, DOWN, buff=0.6)
        why = Text("narrows the mismatch between always-4k training and shorter inference contexts",
                   font_size=20, color=GREY_B).next_to(vl, DOWN, buff=0.3)
        self.play(FadeIn(full), FadeIn(full_l))
        self.play(TransformFromCopy(full, cut), FadeIn(cut_l))
        self.play(FadeIn(why))
        self.next_slide()

        turns = VGroup(
            tok("User 1", CLEAN, w=1.7), tok("Asst 1", CLEAN, w=1.7),
            tok("User 2", CLEAN, w=1.7), tok("Asst 2", CLEAN, w=1.7), tok("User 3", CLEAN, w=1.7),
        ).arrange(RIGHT, buff=0.12).next_to(why, DOWN, buff=1.0)
        self.play(FadeIn(turns, lag_ratio=0.1))
        tgt = turns[3]
        mtgt = tok("[MASK] ×n", MASKC, w=1.7).move_to(tgt)
        pre = Brace(turns[:3], DOWN)
        pre_l = Text("earlier turns = prompt (clean)", font_size=18, color=CLEAN).next_to(pre, DOWN)
        self.play(FadeOut(turns[4]), Transform(tgt, mtgt))
        tl = Text("sampled target turn\n(only it is masked)", font_size=18,
                  color=GREY_B).next_to(tgt, UP, buff=0.3)
        self.play(GrowFromCenter(pre), FadeIn(pre_l), FadeIn(tl))
        self.next_slide()

        # ---- results (bar chart)
        h = self.page("Results: instruct average score")
        data = [("LLaDA-MoE-7B-A1B-Instruct", "~1B", 53.12, ORANGE),
                ("LLaDA-8B-Instruct", "8B", 42.65, BLUE_D),
                ("LLaDA-1.5 (+DPO)", "8B", 45.56, BLUE_D),
                ("Dream-v0-7B", "7B", 46.51, BLUE_D),
                ("Qwen2.5-3B-Instruct (AR)", "3B", 53.51, GREY_C)]
        scale = 7 / 60
        bars = VGroup()
        for name, act, v, col in data:
            lab = Text(f"{name}  [{act} active]", font_size=18)
            bar = Rectangle(width=v * scale, height=0.45, fill_color=col, fill_opacity=0.85, stroke_width=0)
            val = Text(f"{v:.2f}", font_size=18)
            bars.add(VGroup(lab, bar, val))
        labels_w = max(b[0].width for b in bars)
        for i, b in enumerate(bars):
            b[1].move_to([-6.5 + labels_w + 0.3, 1.6 - i * 0.75, 0], aligned_edge=LEFT)
            b[0].next_to(b[1], LEFT, buff=0.3)
            b[2].next_to(b[1], RIGHT, buff=0.15)
        for b in bars:
            self.play(GrowFromEdge(b[1], LEFT), FadeIn(b[0]), FadeIn(b[2]), run_time=0.6)
        self.next_slide()
        self.play(Indicate(bars[0], color=ORANGE))
        gains = Text("Largest gains on math & code:  MATH 58.7 vs 42.2  ·  MBPP 70.0 vs 41.0",
                     font_size=24, color=ACCENT).to_edge(DOWN, buff=0.7)
        self.play(Write(gains))
        self.next_slide()

    # ============================================================ connections
    def connections(self):
        h = self.page("How they connect")
        specs = [
            ("D3PM / SEDD", GREY_C, "general discrete diffusion, complex"),
            ("MDLM", BLUE_D, "objective + recipe, ~110M, perplexity close to AR"),
            ("LLaDA", GREEN_D, "a real LLM: in-context learning, instruction following, reversal"),
            ("LLaDA-MoE", ORANGE, "~1B active params beat the 8B dense diffusion LMs"),
        ]
        edges = [
            "restrict to masking, Rao-Blackwellize the loss",
            "same loss (αₜ = 1 − t → 1/t weight), scale to 8B, add SFT",
            "same loss and sampler, dense FFN → sparse MoE, 2.3T → ~20T tokens",
        ]
        nodes = VGroup()
        for i, (name, col, desc) in enumerate(specs):
            b = labelled_box(name, w=2.8, h=0.7, color=col, fs=24).move_to([-4.6, 2.0 - i * 1.6, 0])
            d = Text(desc, font_size=20).next_to(b, RIGHT, buff=0.4)
            nodes.add(VGroup(b, d))
        self.play(FadeIn(nodes[0]))
        for i, e in enumerate(edges):
            self.next_slide()
            a = Arrow(nodes[i][0].get_bottom(), nodes[i + 1][0].get_top(), buff=0.05, color=WHITE)
            el = Text(e, font_size=18, color=ACCENT).next_to(a, RIGHT, buff=0.3)
            self.play(GrowArrow(a), FadeIn(el))
            self.play(FadeIn(nodes[i + 1], shift=DOWN * 0.2))
        self.next_slide()

        h = self.page("Shared core")
        steps = VGroup(
            labelled_box("Forward:\nmask each token w.p. t", w=3.0, h=1.3, color=GREY_C, fs=18),
            labelled_box("Loss: masked CE × 1/t\n(upper bound on NLL)", w=3.0, h=1.3, color=BLUE_D, fs=18),
            labelled_box("Model: bidirectional\ntransformer", w=3.0, h=1.3, color=PURPLE, fs=18),
            labelled_box("Inference:\niterative unmasking", w=3.0, h=1.3, color=GREEN_D, fs=18),
        ).arrange(RIGHT, buff=0.35).next_to(h, DOWN, buff=0.7)
        for i, s in enumerate(steps):
            self.play(FadeIn(s, shift=UP * 0.2), run_time=0.6)
        self.next_slide()
        sar = Text("Semi-autoregressive / block sampling throughout", font_size=24,
                   weight=BOLD).next_to(steps, DOWN, buff=0.6)
        sar_items = VGroup(
            Text("MDLM introduces it", font_size=22),
            Text("LLaDA treats it as optional", font_size=22),
            Text("LLaDA-MoE uses it by default", font_size=22),
        ).arrange(RIGHT, buff=0.8).next_to(sar, DOWN, buff=0.3)
        self.play(FadeIn(sar))
        self.play(LaggedStart(*[FadeIn(s) for s in sar_items], lag_ratio=0.3))
        self.next_slide()
        cost = Text("Persistent cost: bidirectional attention → no KV cache,\n"
                    "every denoising step runs over the whole sequence.\n"
                    "One reason fewer active parameters (MoE) matters for inference cost.",
                    font_size=22, color=RED_B).to_edge(DOWN, buff=0.4)
        self.play(Write(cost))
        self.next_slide()

        self.play(*[FadeOut(m) for m in self.mobjects])
        end = Text("MDLM → LLaDA → LLaDA-MoE", font_size=48, weight=BOLD)
        self.play(Write(end))
        self.next_slide()
        self.play(FadeOut(end))
